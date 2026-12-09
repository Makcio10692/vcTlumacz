# VC Tłumacz

Napisy z tłumaczeniem na polski tego, co mówią inni na kanale głosowym Discorda.
Wszystko działa lokalnie, na karcie graficznej: Whisper (`turbo`) rozpoznaje mowę, a NLLB-200 1.3B tłumaczy.

> **Mac z M1–M4?** Zobacz [mac/README.md](mac/README.md). To osobny pomocnik (MLX + BlackHole) z tą samą wtyczką.

## Jak to działa

```
Discord ──dźwięk──► głośniki ──(WASAPI loopback)──► pomocnik/tlumacz.py ──► Whisper ──► NLLB ──► napis
   │                                                       ▲                                  │
   └── wtyczka VcTlumacz: „kto teraz mówi” ──────────────────┘◄──────── napisy (HTTP 127.0.0.1:7861) ┘
```

- **pomocnik/tlumacz.py**: nagrywa to, co leci z urządzeń wyjściowych, i tnie to na wypowiedzi.
  Słucha kanału **SteelSeries Sonar – Chat** (tam gra Discord, bez dźwięków gry) i domyślnego urządzenia.
  Przy każdej wypowiedzi bierze dźwięk z Chat, a jeśli tam jest cisza, z domyślnego. Wypowiedzi wycina
  według zielonych obwódek z Discorda (wtedy wie, kto mówi). Rozpoznaje mowę, tłumaczy i udostępnia napisy.
  Gdy wtyczka nie działa, wykrywa mowę po głośności.
- **wtyczka/vcTlumacz**: wtyczka Vencorda. Wysyła pomocnikowi, kto mówi, i pokazuje napisy nad oknem Discorda.
  Ustawienia znajdziesz w Vencord → Wtyczki → VcTlumacz: czas, wielkość czcionki, pozycja i oryginał.
- **Vencord/**: źródła Vencorda zbudowane z tą wtyczką. **Nie przenoś ani nie usuwaj tego folderu**,
  bo Discord ładuje Vencorda właśnie stąd.

## Instalacja od zera

Potrzebujesz: Windowsa, karty NVIDIA (zalecane minimum 6 GB VRAM), Pythona 3.12, Node.js 22+, Gita.

```powershell
git clone https://github.com/Makcio10692/vcTlumacz.git vc-tlumacz
cd vc-tlumacz

# 1. Pomocnik w Pythonie
python -m venv pomocnik\.venv
pomocnik\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
pomocnik\.venv\Scripts\python.exe -m pip install -r pomocnik\requirements.txt

# 2. Vencord ze źródeł z wtyczką
git clone https://github.com/Vendicated/Vencord.git
cd Vencord
npx -y pnpm install --frozen-lockfile
cd ..
.\aktualizuj-vencord.ps1

# 3. Podmiana Vencorda w Discordzie (Discord się zrestartuje)
cd Vencord
npx -y pnpm inject
```

Przy pierwszym uruchomieniu `start.bat` pobierze modele: Whisper turbo (1,5 GB) i NLLB 1.3B (5,5 GB).
NLLB zostanie przekonwertowany do CTranslate2, co trwa kilka minut. Potem włącz wtyczkę w Discordzie:
koło zębate → Vencord → Plugins → VcTlumacz.

## Codzienne używanie

1. Uruchom `start.bat` i poczekaj na komunikat „Gotowe”. Ładowanie modeli trwa kilkanaście sekund.
2. Wejdź na kanał głosowy. Napisy pojawiają się 1–2 s po tym, jak ktoś skończy zdanie.

Opcje `start.bat`, które możesz dopisać po nazwie albo zmienić w pliku:

| opcja | co robi |
|---|---|
| `JEZYKI=de,en,pl` (w pliku) | języki, które Whisper bierze pod uwagę; mniej języków to mniej pomyłek |
| `--pokazuj-polski` | pokazuje też wypowiedzi po polsku (domyślnie są pomijane) |
| `--urzadzenie "Słuchawki"` | słucha innego urządzenia wyjściowego niż domyślne (np. gdy Discord gra na innym) |
| `--lista-urzadzen` | pokazuje urządzenia do wyboru |
| `--whisper large-v3` | dokładniejszy, ale wolniejszy model |
| `--plik nagranie.wav` | test: tłumaczy plik i kończy |

## Aktualizacja Vencorda / zmiany we wtyczce

```powershell
.\aktualizuj-vencord.ps1 -Pull
```

Potem w Discordzie naciśnij Ctrl+R. Wersja z instalatora aktualizowała się sama, a ta wymaga uruchomienia skryptu.

## Wydajność (RTX 5070, z Fortnite w tle)

Rozpoznanie zajmuje około 0,25 s, a tłumaczenie 0,3–0,6 s. Napis pojawia się około 1,5–2 s po końcu zdania.
Dwie rzeczy są tu kluczowe:
- Whisper jest ładowany od razu w fp16 (1,6 GB VRAM). W fp32 zajmuje 3,2 GB i razem z grą zapełnia kartę,
  a wtedy Windows przenosi pamięć karty do RAM-u i wszystko zwalnia kilkukrotnie.
- NLLB działa przez CTranslate2 (int8). Zwykły PyTorch potrzebował ponad 1,2 s na zdanie.

## Ograniczenia

- Jeśli Discord gra na domyślnym urządzeniu zamiast na Sonar Chat, gra albo muzyka grająca w tym samym czasie
  co czyjaś wypowiedź też trafi do Whispera. Najlepiej ustawić w Discordzie wyjście na *SteelSeries Sonar – Chat*.
- Gdy kilka osób mówi naraz, ich słowa trafiają do jednego napisu (podpisanego np. „Hans, Lena”).
- Modele zajmują miejsce na dysku C:. Whisper to 1,5 GB w `%USERPROFILE%\.cache\whisper`. Przekonwertowany NLLB
  to 1,3 GB w `pomocnik\modele`. Oryginalny NLLB w `%USERPROFILE%\.cache\huggingface` potrzebny jest tylko
  do konwersji i można go skasować; zostaw tylko pliki tokenizera. Biblioteki w `pomocnik\.venv` zajmują około 5 GB.
