"""
VC Tłumacz – pomocnik.

Słucha tego, co leci z głośników/słuchawek (WASAPI loopback), wycina wypowiedzi,
rozpoznaje mowę Whisperem i tłumaczy ją na polski modelem NLLB. Wszystko lokalnie.

Wtyczka Vencorda (VcTlumacz) łączy się z tym programem przez http://127.0.0.1:7861:
  - wysyła, kto na kanale właśnie mówi (zielone obwódki z Discorda),
  - odbiera gotowe napisy i pokazuje je w Discordzie.

Bez wtyczki program sam wykrywa mowę po głośności (tryb "vad") – przydaje się do testów.
"""

from __future__ import annotations

import argparse
import collections
import json
import queue
import re
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import gcd
from urllib.parse import parse_qs, urlparse

import os
import warnings
from pathlib import Path

# Wątki OpenMP (CTranslate2) i PyTorcha domyślnie zajmują wszystkie rdzenie i czekają aktywnie,
# zabierając procesor wątkowi, który zleca pracę karcie – w jednym procesie oba modele zwalniały 3–4x.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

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
    t = re.sub(r"[\s]+", " ", t)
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
    # to samo słowo powtórzone w kółko ("ja ja ja ja ja ja")
    if len(slowa) >= 6 and len(set(slowa)) <= 2:
        return True
    return False


def przepróbkuj(x: np.ndarray, sr_z: int) -> np.ndarray:
    if sr_z == SR:
        return x.astype(np.float32)
    from scipy.signal import resample_poly

    g = gcd(SR, sr_z)
    return resample_poly(x, SR // g, sr_z // g).astype(np.float32)


# --------------------------------------------------------------------------- #
#  Rozpoznawanie i tłumaczenie
# --------------------------------------------------------------------------- #
class Silnik:
    """Whisper (openai-whisper, PyTorch) + NLLB przez CTranslate2.

    NLLB w zwykłym PyTorchu jest ograniczany przez procesor (24 warstwy dekodera, setki małych
    operacji na każdy token), co przy włączonej grze dawało >1 s na zdanie. CTranslate2 robi
    tę pętlę w C++ i schodzi do ~0,3 s."""

    def __init__(self, whisper_model: str, nllb_model: str, jezyki: list[str] | None):
        import torch
        import whisper

        self.torch = torch
        self.whisper = whisper
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if self.dev == "cpu":
            print("! Brak CUDA – działam na procesorze (będzie wolno).")
        else:
            print(f"Karta: {torch.cuda.get_device_name(0)}")

        print(f"Ładuję Whisper '{whisper_model}' (za pierwszym razem pobiera się model)…")
        torch.set_num_threads(2)
        # Ładuję na procesor, zamieniam na fp16 i dopiero wtedy wysyłam na kartę. Wersja fp32 zajmuje
        # 3,2 GB VRAM-u – razem z grą to tyle, że Windows zaczyna wyrzucać pamięć karty do RAM-u
        # i wszystko zwalnia kilkukrotnie. W fp16 to 1,6 GB (wynik ten sam).
        self.asr = whisper.load_model(whisper_model, device="cpu")
        self.jezyki = jezyki
        self.fp16 = self.dev == "cuda"
        if self.fp16:
            self.asr.half()
            for mod in self.asr.modules():
                if isinstance(mod, torch.nn.LayerNorm):
                    mod.float()  # LayerNorm Whispera liczy w fp32
        self.asr.to(self.dev)

        print(f"Ładuję tłumacza '{nllb_model}'…")
        self.tok, self.mt = self._zaladuj_nllb(nllb_model)

        # rozgrzewka, żeby pierwsza prawdziwa wypowiedź nie czekała na inicjalizację kerneli
        self.rozpoznaj(np.zeros(SR, dtype=np.float32))
        self.przetlumacz("Hallo, wie geht's?", "de")
        print("Modele gotowe.")

    def _zaladuj_nllb(self, nazwa: str):
        import ctranslate2
        from transformers import AutoTokenizer

        katalog = MODELE / (nazwa.split("/")[-1] + "-ct2")
        if not (katalog / "model.bin").exists():
            print("  Pierwsze uruchomienie: pobieram i konwertuję model tłumacza (kilka minut)…")
            from ctranslate2.converters import TransformersConverter

            katalog.parent.mkdir(parents=True, exist_ok=True)
            TransformersConverter(nazwa).convert(str(katalog), quantization="int8_float16", force=True)
        tok = AutoTokenizer.from_pretrained(nazwa)
        if self.dev == "cuda":
            mt = ctranslate2.Translator(
                str(katalog), device="cuda", compute_type="int8_float16", inter_threads=1, intra_threads=1
            )
        else:
            mt = ctranslate2.Translator(str(katalog), device="cpu", compute_type="int8", intra_threads=4)
        return tok, mt

    def rozpoznaj(self, audio: np.ndarray) -> tuple[str, str]:
        """Jedno przejście kodera Whispera: z tych samych cech wykrywam język i dekoduję."""
        w, torch = self.whisper, self.torch
        mel = w.log_mel_spectrogram(w.pad_or_trim(audio), n_mels=self.asr.dims.n_mels).to(self.dev)
        if self.fp16:
            mel = mel.half()
        with torch.inference_mode():
            cechy = self.asr.encoder(mel.unsqueeze(0))
            _, probs = self.asr.detect_language(cechy)
            p = probs[0]
            kandydaci = [k for k in (self.jezyki or p.keys()) if k in p] or list(p.keys())
            jezyk = max(kandydaci, key=lambda k: p[k])
            r = w.decode(
                self.asr,
                cechy,
                w.DecodingOptions(language=jezyk, task="transcribe", without_timestamps=True, fp16=self.fp16, temperature=0.0),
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
#  Przechwytywanie dźwięku z głośników
# --------------------------------------------------------------------------- #
class Zrodlo:
    """Jedno urządzenie wyjściowe nagrywane przez WASAPI loopback."""

    def __init__(self, pa_mod, pa, urz: dict, nowe: queue.Queue):
        self.pa_mod, self.pa, self.urz, self.nowe = pa_mod, pa, urz, nowe
        self.nazwa = urz["name"].replace(" [Loopback]", "")
        self.sr = int(urz["defaultSampleRate"])
        self.kanaly = max(1, int(urz["maxInputChannels"]))
        self.lock = threading.Lock()
        self.kawalki: collections.deque = collections.deque()  # (czas_konca, próbki)

    def start(self):
        def cb(dane, ile, info, status):
            x = np.frombuffer(dane, dtype=np.float32)
            if self.kanaly > 1:
                # przód L/P – przy wirtualnych 7.1 (np. Sonar) reszta kanałów jest pusta i tylko ścisza
                x = x.reshape(-1, self.kanaly)[:, :2].mean(axis=1)
            teraz = time.monotonic()
            with self.lock:
                self.kawalki.append((teraz, x.copy()))
                while self.kawalki and teraz - self.kawalki[0][0] > 45:
                    self.kawalki.popleft()
            self.nowe.put((teraz, float(np.sqrt(np.mean(x * x))) if x.size else 0.0))
            return (None, self.pa_mod.paContinue)

        self.stream = self.pa.open(
            format=self.pa_mod.paFloat32,
            channels=self.kanaly,
            rate=self.sr,
            input=True,
            input_device_index=self.urz["index"],
            frames_per_buffer=int(self.sr * 0.03),
            stream_callback=cb,
        )
        self.stream.start_stream()
        print(f"Słucham: {self.nazwa} ({self.sr} Hz, {self.kanaly} kan.)")

    def wytnij(self, t0: float, t1: float) -> np.ndarray:
        with self.lock:
            czesci = [x for (t, x) in self.kawalki if t0 <= t <= t1]
        if not czesci:
            return np.zeros(0, dtype=np.float32)
        return przepróbkuj(np.concatenate(czesci), self.sr)


class Nagrywanie:
    """Nagrywa jedno lub kilka urządzeń wyjściowych naraz.

    Bez --urzadzenie: domyślne urządzenie Windows, a jeśli jest SteelSeries Sonar – także jego kanał
    "Chat" (tam zwykle gra Discord, bez dźwięków gry). Przy każdej wypowiedzi biorę pierwsze źródło
    z listy, na którym faktycznie coś słychać."""

    CISZA_SZCZYT = 0.004

    def __init__(self, nazwa_urzadzenia: str | None):
        import pyaudiowpatch as pyaudio

        self.pa_mod = pyaudio
        self.pa = pyaudio.PyAudio()
        self.nowe: queue.Queue = queue.Queue()  # (czas, rms) ze wszystkich źródeł – dla trybu vad
        self.zrodla = [Zrodlo(pyaudio, self.pa, u, self.nowe) for u in self._wybierz(nazwa_urzadzenia)]
        self.ostatnie_uzyte: str | None = None

    def _wybierz(self, nazwa: str | None) -> list[dict]:
        pa = self.pa
        loopy = list(pa.get_loopback_device_info_generator())
        if not loopy:
            raise SystemExit("Nie znalazłem żadnego urządzenia loopback WASAPI.")
        if nazwa:
            pasujace = [d for d in loopy if nazwa.lower() in d["name"].lower()]
            if not pasujace:
                raise SystemExit(f"Nie ma urządzenia zawierającego '{nazwa}'. Użyj --lista-urzadzen.")
            return pasujace[:1]
        wybrane = [d for d in loopy if "sonar - chat" in d["name"].lower()]
        wasapi = pa.get_host_api_info_by_type(self.pa_mod.paWASAPI)
        domyslne = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        dom = next((d for d in loopy if domyslne["name"] in d["name"]), loopy[0])
        if all(d["index"] != dom["index"] for d in wybrane):
            wybrane.append(dom)
        return wybrane

    def start(self):
        for z in self.zrodla:
            z.start()

    def wytnij(self, t0: float, t1: float) -> np.ndarray:
        audio = np.zeros(0, dtype=np.float32)
        for z in self.zrodla:
            audio = z.wytnij(t0, t1)
            if audio.size and float(np.max(np.abs(audio))) >= self.CISZA_SZCZYT:
                if len(self.zrodla) > 1 and z.nazwa != self.ostatnie_uzyte:
                    print(f"[źródło] {z.nazwa}")
                self.ostatnie_uzyte = z.nazwa
                return audio
        return audio


# --------------------------------------------------------------------------- #
#  Stan wspólny (HTTP <-> dzielenie na wypowiedzi <-> silnik)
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
    PO = 0.35  # ile dźwięku po końcu (musi być <= CISZA, bo nowszego dźwięku jeszcze nie ma)
    CISZA = 0.4  # tyle ciszy kończy wypowiedź (Discord i tak gasi obwódkę z małym opóźnieniem)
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

            # głośność (tryb vad) – przerabiam wszystkie nowe kawałki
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
            return  # cisza (np. wyciszone słuchawki w Discordzie)
        if szczyt < 0.4:
            audio = audio * min(8.0, 0.6 / szczyt)  # ciche głosy podciągam
        if self.kolejka.qsize() > 6:
            try:
                self.kolejka.get_nowait()  # zaległości – wyrzucam najstarsze
            except queue.Empty:
                pass
        self.kolejka.put((audio, seg["mowcy"]))


def pracownik(silnik: Silnik, stan: Stan, kolejka: queue.Queue, pomijaj_pl: bool):
    while True:
        audio, mowcy = kolejka.get()
        t0 = time.perf_counter()
        try:
            jezyk, tekst = silnik.rozpoznaj(audio)
            if not tekst or to_halucynacja(tekst):
                continue
            if jezyk == "pl" and pomijaj_pl:
                continue
            tlum = silnik.przetlumacz(tekst, jezyk)
        except Exception as e:  # noqa: BLE001
            print(f"! Błąd przy rozpoznawaniu: {e!r}")
            continue
        kto = ", ".join(mowcy.values()) if mowcy else ""
        stan.dodaj_napis(kto=kto, ids=list(mowcy.keys()), jezyk=jezyk, oryginal=tekst, tlumaczenie=tlum)
        ms = int((time.perf_counter() - t0) * 1000)
        print(f"[{kto or '?'}] ({jezyk}, {ms} ms) {tekst}\n    → {tlum}")


# --------------------------------------------------------------------------- #
#  Serwer HTTP dla wtyczki (tylko 127.0.0.1)
# --------------------------------------------------------------------------- #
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
def main():
    ap = argparse.ArgumentParser(description="VC Tłumacz – rozpoznawanie i tłumaczenie mowy z Discorda na polski")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--whisper", default="turbo", help="model Whispera: turbo, large-v3, medium, small…")
    ap.add_argument("--nllb", default="facebook/nllb-200-distilled-1.3B", help="model tłumacza z Hugging Face")
    ap.add_argument("--jezyki", default="", help="dozwolone języki, np. de,en,pl (pusto = wszystkie)")
    ap.add_argument("--pokazuj-polski", action="store_true", help="nie pomijaj wypowiedzi po polsku")
    ap.add_argument("--tryb", choices=["auto", "discord", "vad"], default="auto")
    ap.add_argument("--urzadzenie", default=None, help="fragment nazwy urządzenia wyjściowego (domyślne: systemowe)")
    ap.add_argument("--lista-urzadzen", action="store_true", help="pokaż urządzenia i zakończ")
    ap.add_argument("--plik", default=None, help="test: przetłumacz plik WAV i zakończ")
    a = ap.parse_args()

    if a.lista_urzadzen:
        import pyaudiowpatch as pyaudio

        pa = pyaudio.PyAudio()
        for d in pa.get_loopback_device_info_generator():
            print(f"  {d['name']}")
        return

    jezyki = [j.strip() for j in a.jezyki.split(",") if j.strip()] or None
    silnik = Silnik(a.whisper, a.nllb, jezyki)

    if a.plik:
        from scipy.io import wavfile

        sr, x = wavfile.read(a.plik)
        if x.dtype.kind in "iu":
            x = x.astype(np.float32) / np.iinfo(x.dtype).max
        if x.ndim > 1:
            x = x.mean(axis=1)
        audio = przepróbkuj(x.astype(np.float32), sr)
        t0 = time.perf_counter()
        jezyk, tekst = silnik.rozpoznaj(audio)
        tlum = silnik.przetlumacz(tekst, jezyk) if tekst else ""
        print(f"({jezyk}, {int((time.perf_counter() - t0) * 1000)} ms) {tekst}\n    → {tlum}")
        return

    stan = Stan()
    kolejka: queue.Queue = queue.Queue()
    nagr = Nagrywanie(a.urzadzenie)
    nagr.start()
    Dzielnik(nagr, stan, kolejka, a.tryb).start()
    threading.Thread(target=pracownik, args=(silnik, stan, kolejka, not a.pokazuj_polski), daemon=True).start()

    serwer = ThreadingHTTPServer(("127.0.0.1", a.port), zrob_handler(stan))
    stan.gotowe = True
    print(f"Gotowe. Wtyczka łączy się z http://127.0.0.1:{a.port}  (Ctrl+C kończy)")
    try:
        serwer.serve_forever()
    except KeyboardInterrupt:
        print("Koniec.")


if __name__ == "__main__":
    main()
