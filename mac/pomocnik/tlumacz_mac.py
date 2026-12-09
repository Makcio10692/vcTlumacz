"""
VC Tłumacz – pomocnik dla macOS (Apple Silicon M1–M4).

Dźwięk z Discorda bierze z wirtualnego urządzenia BlackHole (Discord gra na „urządzenie
wielowyjściowe” = słuchawki + BlackHole), wycina wypowiedzi, rozpoznaje mowę Whisperem na MLX
(GPU w układzie Apple) i tłumaczy na polski modelem NLLB przez CTranslate2 (CPU). Wszystko lokalnie.

Wtyczka Vencorda (VcTlumacz – ta sama co na Windowsie) łączy się z tym programem przez
http://127.0.0.1:7861: wysyła, kto na kanale mówi, i odbiera gotowe napisy.
Bez wtyczki program wykrywa mowę po głośności (tryb "vad").
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import platform
import queue
import re
import sys
import threading
import time
import unicodedata
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import gcd
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

SR = 16000  # Whisper chce 16 kHz mono
MODELE = Path(__file__).resolve().parent / "modele"

# Kody języków Whispera -> kody NLLB (FLORES-200)
NLLB = {
    "de": "deu_Latn", "en": "eng_Latn", "pl": "pol_Latn", "ru": "rus_Cyrl", "uk": "ukr_Cyrl",
    "fr": "fra_Latn", "es": "spa_Latn", "it": "ita_Latn", "nl": "nld_Latn", "cs": "ces_Latn",
    "sk": "slk_Latn", "pt": "por_Latn", "tr": "tur_Latn", "sv": "swe_Latn", "da": "dan_Latn",
    "no": "nob_Latn", "nn": "nno_Latn", "fi": "fin_Latn", "hu": "hun_Latn", "ro": "ron_Latn",
    "bg": "bul_Cyrl", "hr": "hrv_Latn", "sr": "srp_Cyrl", "sl": "slv_Latn", "lt": "lit_Latn",
    "lv": "lvs_Latn", "et": "est_Latn", "el": "ell_Grek", "be": "bel_Cyrl", "ja": "jpn_Jpan",
    "zh": "zho_Hans", "ko": "kor_Hang", "ar": "arb_Arab", "he": "heb_Hebr", "hi": "hin_Deva",
    "vi": "vie_Latn", "id": "ind_Latn", "th": "tha_Thai", "fa": "pes_Arab",
}

# Typowe "zmyślenia" Whispera na ciszy/szumie (głównie z napisów do filmów)
HALUCYNACJE_CALE = {
    "vielen dank", "vielen dank fürs zuschauen", "danke fürs zuschauen", "danke schön",
    "tschüss", "bis zum nächsten mal", "thank you", "thanks for watching",
    "thank you for watching", "you", "bye", "dziękuję", "dzięki za obejrzenie",
    "dziękuję za uwagę", "dziękuję bardzo", "so", "okay", "ähm", "hmm", "mhm",
}
HALUCYNACJE_FRAGMENTY = (
    "untertitel", "untertitelung", "amara.org", "copyright", "zdf", "swr ", "ard text",
    "subtitles by", "napisy wykonane", "napisy stworzone", "napisy przygotowa",
    "www.", ".com", "transkrypcja", "subscribe", "abonniert", "subskryb",
)


def normalizuj(tekst: str) -> str:
    t = unicodedata.normalize("NFC", tekst).lower().strip()
    t = re.sub(r"\s+", " ", t)
    return t.strip(" .,!?…-–—\"'„”«»()[]")


def to_halucynacja(tekst: str) -> bool:
    n = normalizuj(tekst)
    if len(n) < 2 or not re.search(r"\w", n):
        return True
    if n in HALUCYNACJE_CALE:
        return True
    if any(f in n for f in HALUCYNACJE_FRAGMENTY):
        return True
    slowa = n.split()
    if len(slowa) >= 6 and len(set(slowa)) <= 2:  # "ja ja ja ja ja ja"
        return True
    return False


def przepróbkuj(x: np.ndarray, sr_z: int) -> np.ndarray:
    if sr_z == SR:
        return x.astype(np.float32)
    from scipy.signal import resample_poly

    g = gcd(SR, sr_z)
    return resample_poly(x, SR // g, sr_z // g).astype(np.float32)


# --------------------------------------------------------------------------- #
#  Rozpoznawanie (MLX Whisper) i tłumaczenie (NLLB / CTranslate2)
#  UWAGA: wszystko, co dotyka MLX, musi działać w tym samym (głównym) wątku –
#  nowsze MLX mają strumienie GPU per wątek.
# --------------------------------------------------------------------------- #
class Silnik:
    def __init__(self, whisper_repo: str, nllb_model: str, jezyki: list[str] | None, watki: int):
        import mlx.core as mx
        from mlx_whisper import audio as wa
        from mlx_whisper import decoding as wd
        from mlx_whisper.load_models import load_model

        self.mx, self.wa, self.wd = mx, wa, wd
        self.jezyki = jezyki

        print(f"Ładuję Whisper '{whisper_repo}' (za pierwszym razem pobiera się ~1,6 GB)…")
        self.asr = load_model(whisper_repo, dtype=mx.float16)

        print(f"Ładuję tłumacza '{nllb_model}'…")
        self.tok, self.mt = self._zaladuj_nllb(nllb_model, watki)

        # rozgrzewka – pierwsza prawdziwa wypowiedź nie czeka na kompilację kerneli Metal
        self.rozpoznaj(np.zeros(SR, dtype=np.float32))
        self.przetlumacz("Hallo, wie geht's?", "de")
        print("Modele gotowe.")

    def _zaladuj_nllb(self, nazwa: str, watki: int):
        import ctranslate2
        from transformers import AutoTokenizer

        katalog = MODELE / (nazwa.split("/")[-1] + "-ct2")
        if not (katalog / "model.bin").exists():
            print("  Pierwsze uruchomienie: pobieram i konwertuję model tłumacza (kilka minut)…")
            from ctranslate2.converters import TransformersConverter

            katalog.parent.mkdir(parents=True, exist_ok=True)
            TransformersConverter(nazwa).convert(str(katalog), quantization="int8", force=True)
        tok = AutoTokenizer.from_pretrained(nazwa)
        try:
            mt = ctranslate2.Translator(str(katalog), device="cpu", compute_type="int8", intra_threads=watki)
        except ValueError:
            mt = ctranslate2.Translator(str(katalog), device="cpu", compute_type="auto", intra_threads=watki)
        return tok, mt

    def rozpoznaj(self, audio: np.ndarray) -> tuple[str, str]:
        """Jedno przejście kodera: z tych samych cech wykrywam język i dekoduję."""
        mx, wa, wd = self.mx, self.wa, self.wd
        # tak samo jak mlx_whisper.transcribe: dopełnienie ciszą do 30 s, potem 3000 ramek
        mel = wa.log_mel_spectrogram(audio, n_mels=self.asr.dims.n_mels, padding=wa.N_SAMPLES)
        mel = wa.pad_or_trim(mel, wa.N_FRAMES, axis=-2).astype(mx.float16)
        cechy = self.asr.encoder(mel[None])
        _, probs = wd.detect_language(self.asr, cechy)
        p = probs[0]
        kandydaci = [k for k in (self.jezyki or p.keys()) if k in p] or list(p.keys())
        jezyk = max(kandydaci, key=lambda k: p[k])
        r = wd.decode(
            self.asr,
            cechy,
            wd.DecodingOptions(language=jezyk, task="transcribe", without_timestamps=True, fp16=True, temperature=0.0),
        )[0]
        tekst = r.text.strip()
        if r.no_speech_prob > 0.6 and r.avg_logprob < -0.8:
            tekst = ""
        elif r.compression_ratio > 2.4 or r.avg_logprob < -1.3:
            tekst = ""
        return jezyk, tekst

    def przetlumacz(self, tekst: str, jezyk: str) -> str:
        if jezyk == "pl":
            return tekst
        kod = NLLB.get(jezyk)
        if not kod:
            return tekst  # język, którego NLLB tu nie zna – pokaż oryginał
        zdania = [z for z in re.split(r"(?<=[.!?…])\s+", tekst) if z.strip()] or [tekst]
        self.tok.src_lang = kod
        tokeny = [self.tok.convert_ids_to_tokens(self.tok.encode(z)) for z in zdania]
        # beam_size=1: przy większych wiązkach NLLB potrafił uciąć drugą połowę zdania
        wyniki = self.mt.translate_batch(
            tokeny,
            target_prefix=[["pol_Latn"]] * len(tokeny),
            beam_size=1,
            max_decoding_length=200,
            repetition_penalty=1.1,
        )
        out = [self.tok.decode(self.tok.convert_tokens_to_ids(w.hypotheses[0][1:])) for w in wyniki]
        return " ".join(o.strip() for o in out).strip()


# --------------------------------------------------------------------------- #
#  Nagrywanie z BlackHole (albo innego urządzenia wejściowego)
# --------------------------------------------------------------------------- #
def urzadzenia_wejsciowe() -> list[tuple[int, dict]]:
    import sounddevice as sd

    return [(i, d) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


class Nagrywanie:
    CISZA_SZCZYT = 0.004

    def __init__(self, nazwa: str):
        import sounddevice as sd

        self.sd = sd
        wej = urzadzenia_wejsciowe()
        pasujace = [(i, d) for i, d in wej if nazwa.lower() in d["name"].lower()]
        if not pasujace:
            print(f"! Nie widzę urządzenia wejściowego zawierającego „{nazwa}”. Dostępne:")
            for _, d in wej:
                print(f"    {d['name']}")
            print("  Zainstaluj BlackHole 2ch (patrz README) albo podaj --urzadzenie \"…\".")
            raise SystemExit(1)
        self.idx, dev = pasujace[0]
        self.nazwa = dev["name"]
        self.sr = int(dev["default_samplerate"])
        self.kanaly = max(1, min(2, int(dev["max_input_channels"])))
        self.lock = threading.Lock()
        self.kawalki: collections.deque = collections.deque()  # (czas_konca, próbki)
        self.nowe: queue.Queue = queue.Queue()  # (czas, rms) – dla trybu vad

    def start(self):
        def cb(indata, frames, time_info, status):
            x = indata.mean(axis=1) if indata.ndim > 1 else indata
            x = np.array(x, dtype=np.float32, copy=True)
            teraz = time.monotonic()
            with self.lock:
                self.kawalki.append((teraz, x))
                while self.kawalki and teraz - self.kawalki[0][0] > 45:
                    self.kawalki.popleft()
            self.nowe.put((teraz, float(np.sqrt(np.mean(x * x))) if x.size else 0.0))

        self.stream = self.sd.InputStream(
            device=self.idx,
            channels=self.kanaly,
            samplerate=self.sr,
            dtype="float32",
            blocksize=int(self.sr * 0.03),
            callback=cb,
        )
        self.stream.start()
        print(f"Słucham: {self.nazwa} ({self.sr} Hz, {self.kanaly} kan.)")

    def wytnij(self, t0: float, t1: float) -> np.ndarray:
        with self.lock:
            czesci = [x for (t, x) in self.kawalki if t0 <= t <= t1]
        if not czesci:
            return np.zeros(0, dtype=np.float32)
        return przepróbkuj(np.concatenate(czesci), self.sr)


# --------------------------------------------------------------------------- #
#  Stan wspólny, dzielenie na wypowiedzi, serwer HTTP
# --------------------------------------------------------------------------- #
class Stan:
    def __init__(self):
        self.lock = threading.Lock()
        self.mowia: dict[str, str] = {}  # userId -> nazwa (wg Discorda)
        self.ostatni_kontakt = 0.0  # kiedy wtyczka ostatnio się odezwała
        self.napisy: collections.deque = collections.deque(maxlen=300)
        self.nastepne_id = 1
        self.gotowe = False
        self.tryb = "vad"

    def wtyczka_polaczona(self) -> bool:
        return time.monotonic() - self.ostatni_kontakt < 5

    def dodaj_napis(self, **pola) -> dict:
        with self.lock:
            n = {"id": self.nastepne_id, "czas": time.time(), **pola}
            self.nastepne_id += 1
            self.napisy.append(n)
            return n


class Dzielnik(threading.Thread):
    """Tnie strumień na wypowiedzi. Gdy wtyczka działa – wg tego, kto mówi w Discordzie,
    w przeciwnym razie wg głośności."""

    PRZED = 0.35  # ile dźwięku wziąć sprzed początku mówienia
    PO = 0.35  # ile dźwięku po końcu (musi być <= CISZA)
    CISZA = 0.4  # tyle ciszy kończy wypowiedź
    MAKS = 12.0  # dłuższe wypowiedzi tnę na kawałki, żeby napisy nie czekały
    MIN = 0.4

    def __init__(self, nagr: Nagrywanie, stan: Stan, kolejka: queue.Queue, wymuszony_tryb: str):
        super().__init__(daemon=True)
        self.nagr, self.stan, self.kolejka = nagr, stan, kolejka
        self.wymuszony = wymuszony_tryb
        self.szum = 0.003
        self.ostatni_glos_vad = 0.0

    def run(self):
        seg = None  # {"start", "glos", "mowcy"}
        while True:
            time.sleep(0.05)
            teraz = time.monotonic()

            while True:
                try:
                    t, rms = self.nagr.nowe.get_nowait()
                except queue.Empty:
                    break
                prog = max(0.006, self.szum * 3.5)
                if rms > prog:
                    self.ostatni_glos_vad = t
                else:
                    self.szum = 0.995 * self.szum + 0.005 * max(rms, 1e-5)

            tryb = self.wymuszony
            if tryb == "auto":
                tryb = "discord" if self.stan.wtyczka_polaczona() else "vad"
            if tryb != self.stan.tryb:
                print(f"[tryb] {'wg Discorda (kto mówi)' if tryb == 'discord' else 'wg głośności'}")
                self.stan.tryb = tryb
                seg = None

            if tryb == "discord":
                with self.stan.lock:
                    mowia = dict(self.stan.mowia)
                glos_teraz = bool(mowia)
            else:
                mowia = {}
                glos_teraz = teraz - self.ostatni_glos_vad < 0.1

            if glos_teraz:
                if seg is None:
                    seg = {"start": teraz - self.PRZED, "glos": teraz, "mowcy": {}}
                seg["glos"] = teraz
                seg["mowcy"].update(mowia)

            if seg is None:
                continue

            if not glos_teraz and teraz - seg["glos"] > self.CISZA:
                self._oddaj(seg, seg["glos"] + self.PO)
                seg = None
            elif teraz - seg["start"] > self.MAKS:
                self._oddaj(seg, teraz)
                seg = {"start": teraz - 0.15, "glos": teraz, "mowcy": dict(mowia)} if glos_teraz else None

    def _oddaj(self, seg: dict, koniec: float):
        audio = self.nagr.wytnij(seg["start"], koniec)
        if audio.size < SR * self.MIN:
            return
        szczyt = float(np.max(np.abs(audio)))
        if szczyt < Nagrywanie.CISZA_SZCZYT:
            return  # cisza – np. Discord nie gra na urządzenie z BlackHole
        if szczyt < 0.4:
            audio = audio * min(8.0, 0.6 / szczyt)  # ciche głosy podciągam
        if self.kolejka.qsize() > 6:
            try:
                self.kolejka.get_nowait()  # zaległości – wyrzucam najstarsze
            except queue.Empty:
                pass
        self.kolejka.put((audio, seg["mowcy"]))


def zrob_handler(stan: Stan):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, kod: int, obj):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(kod)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/napisy":
                stan.ostatni_kontakt = time.monotonic()
                po = int(parse_qs(u.query).get("po", ["0"])[0] or 0)
                with stan.lock:
                    nowe = [n for n in stan.napisy if n["id"] > po]
                    ostatnie = stan.nastepne_id - 1
                self._json(200, {"napisy": nowe, "ostatnie": ostatnie, "gotowe": stan.gotowe, "tryb": stan.tryb})
            elif u.path == "/status":
                self._json(200, {"gotowe": stan.gotowe, "tryb": stan.tryb})
            else:
                self._json(404, {"blad": "nie ma"})

        def do_POST(self):
            u = urlparse(self.path)
            dl = int(self.headers.get("Content-Length") or 0)
            try:
                dane = json.loads(self.rfile.read(dl) or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"blad": "zły JSON"})
            stan.ostatni_kontakt = time.monotonic()
            if u.path == "/mowi":
                uid = str(dane.get("id", ""))
                with stan.lock:
                    if dane.get("mowi"):
                        stan.mowia[uid] = str(dane.get("nazwa") or uid)
                    else:
                        stan.mowia.pop(uid, None)
                self._json(200, {"ok": True})
            elif u.path == "/reset":
                with stan.lock:
                    stan.mowia.clear()
                self._json(200, {"ok": True})
            else:
                self._json(404, {"blad": "nie ma"})

    return H


# --------------------------------------------------------------------------- #
#  Narzędzia: lista urządzeń, test poziomu dźwięku
# --------------------------------------------------------------------------- #
def test_dzwieku(nazwa: str, sekundy: float = 15):
    """Pokazuje pasek głośności z wybranego urządzenia – do sprawdzenia konfiguracji BlackHole."""
    nagr = Nagrywanie(nazwa)
    nagr.start()
    print(f"Mów do kogoś na Discordzie / puść coś w Discordzie. Test trwa {int(sekundy)} s.\n")
    koniec = time.monotonic() + sekundy
    szczyt = 0.0
    while time.monotonic() < koniec:
        time.sleep(0.1)
        rms = 0.0
        while True:
            try:
                _, r = nagr.nowe.get_nowait()
                rms = max(rms, r)
            except queue.Empty:
                break
        szczyt = max(szczyt, rms)
        pasek = "█" * min(40, int(rms * 400))
        print(f"\r  {pasek:<40} {rms:.4f}", end="", flush=True)
    print()
    if szczyt < 0.002:
        print("! Cisza. Discord nie gra na urządzenie z BlackHole – sprawdź „Urządzenie wyjściowe” w Discordzie.")
    else:
        print("OK – dźwięk dochodzi.")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="VC Tłumacz (macOS) – tłumaczenie mowy z Discorda na polski")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--whisper", default="mlx-community/whisper-large-v3-turbo", help="model Whispera (MLX) z Hugging Face")
    ap.add_argument("--nllb", default="facebook/nllb-200-distilled-1.3B", help="model tłumacza z Hugging Face")
    ap.add_argument("--jezyki", default="", help="dozwolone języki, np. de,en,pl (pusto = wszystkie)")
    ap.add_argument("--pokazuj-polski", action="store_true", help="nie pomijaj wypowiedzi po polsku")
    ap.add_argument("--tryb", choices=["auto", "discord", "vad"], default="auto")
    ap.add_argument("--urzadzenie", default="BlackHole", help="fragment nazwy urządzenia wejściowego (domyślnie BlackHole)")
    ap.add_argument("--watki", type=int, default=4, help="wątki procesora dla tłumacza")
    ap.add_argument("--lista-urzadzen", action="store_true", help="pokaż urządzenia wejściowe i zakończ")
    ap.add_argument("--test-dzwieku", action="store_true", help="pokaż poziom dźwięku z urządzenia i zakończ")
    ap.add_argument("--plik", default=None, help="test: przetłumacz plik WAV i zakończ")
    a = ap.parse_args()

    if a.lista_urzadzen:
        for _, d in urzadzenia_wejsciowe():
            print(f"  {d['name']}")
        return
    if a.test_dzwieku:
        test_dzwieku(a.urzadzenie)
        return

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        print("! Ta wersja jest dla Maców z M1–M4 (MLX). Na Windowsie użyj pomocnik/tlumacz.py.")

    jezyki = [j.strip() for j in a.jezyki.split(",") if j.strip()] or None

    # przy --plik nie potrzeba nagrywania ani serwera
    if a.plik:
        from scipy.io import wavfile

        silnik = Silnik(a.whisper, a.nllb, jezyki, a.watki)
        sr, x = wavfile.read(a.plik)
        if x.dtype.kind in "iu":
            x = x.astype(np.float32) / np.iinfo(x.dtype).max
        if x.ndim > 1:
            x = x.mean(axis=1)
        audio = przepróbkuj(x.astype(np.float32), sr)
        t0 = time.perf_counter()
        jezyk, tekst = silnik.rozpoznaj(audio)
        t1 = time.perf_counter()
        tlum = silnik.przetlumacz(tekst, jezyk) if tekst else ""
        t2 = time.perf_counter()
        print(f"({jezyk}, rozpoznanie {int((t1 - t0) * 1000)} ms, tłumaczenie {int((t2 - t1) * 1000)} ms) {tekst}\n    → {tlum}")
        return

    # Najpierw urządzenie (szybki błąd, jeśli brak BlackHole), potem modele.
    nagr = Nagrywanie(a.urzadzenie)
    silnik = Silnik(a.whisper, a.nllb, jezyki, a.watki)

    stan = Stan()
    kolejka: queue.Queue = queue.Queue()
    nagr.start()
    Dzielnik(nagr, stan, kolejka, a.tryb).start()
    serwer = ThreadingHTTPServer(("127.0.0.1", a.port), zrob_handler(stan))
    threading.Thread(target=serwer.serve_forever, daemon=True).start()
    stan.gotowe = True
    print(f"Gotowe. Wtyczka łączy się z http://127.0.0.1:{a.port}  (Ctrl+C kończy)")

    # Rozpoznawanie i tłumaczenie w głównym wątku (MLX).
    pomijaj_pl = not a.pokazuj_polski
    ostrzezono = False
    try:
        while True:
            try:
                audio, mowcy = kolejka.get(timeout=0.5)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            try:
                jezyk, tekst = silnik.rozpoznaj(audio)
                if not tekst or to_halucynacja(tekst) or (jezyk == "pl" and pomijaj_pl):
                    continue
                t1 = time.perf_counter()
                tlum = silnik.przetlumacz(tekst, jezyk)
                t2 = time.perf_counter()
            except Exception as e:  # noqa: BLE001
                print(f"! Błąd przy rozpoznawaniu: {e!r}")
                continue
            kto = ", ".join(mowcy.values()) if mowcy else ""
            stan.dodaj_napis(kto=kto, ids=list(mowcy.keys()), jezyk=jezyk, oryginal=tekst, tlumaczenie=tlum)
            print(f"[{kto or '?'}] ({jezyk}, {int((t1 - t0) * 1000)}+{int((t2 - t1) * 1000)} ms) {tekst}\n    → {tlum}")
            if not ostrzezono and t2 - t1 > 1.5 and "1.3B" in a.nllb:
                print("  (tłumaczenie trwa długo – spróbuj szybszego modelu: --nllb facebook/nllb-200-distilled-600M)")
                ostrzezono = True
    except KeyboardInterrupt:
        print("Koniec.")


if __name__ == "__main__":
    main()
