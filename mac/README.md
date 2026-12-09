# VC Tłumacz na Maca (M1–M4)

To osobna wersja pomocnika na macOS. Wtyczka Vencorda jest ta sama co na Windowsie (`../wtyczka/vcTlumacz`).
Zmieniają się tylko nagrywanie dźwięku i silniki:

| | Windows (`../pomocnik`) | Mac (`mac/pomocnik`) |
|---|---|---|
| dźwięk z Discorda | WASAPI loopback (Sonar Chat) | **BlackHole** + urządzenie wielowyjściowe |
| rozpoznawanie mowy | Whisper turbo, PyTorch + CUDA | Whisper turbo, **MLX** (GPU w układzie Apple) |
| tłumaczenie | NLLB 1.3B, CTranslate2 na karcie NVIDIA | NLLB 1.3B, CTranslate2 na **procesorze** (int8) |

> Ta wersja **nie była jeszcze uruchamiana na prawdziwym Macu**. Jeśli coś się wysypie,
> skopiuj cały tekst z okna Terminala i wyślij go dalej.

## Instalacja

Potrzebujesz Homebrew (https://brew.sh), a przez niego `brew install python@3.12 node git`.

```bash
git clone https://github.com/Makcio10692/vcTlumacz.git vc-tlumacz
cd vc-tlumacz/mac
./instaluj.command
```

Skrypt instaluje biblioteki Pythona, proponuje instalację BlackHole, buduje Vencorda z wtyczką i na koniec
proponuje podmianę Vencorda w Discordzie.

Jeśli macOS nie pozwoli zmienić Discorda, wejdź w **Ustawienia systemowe → Prywatność i ochrona →
Zarządzanie aplikacjami**, włącz **Terminal** i uruchom skrypt jeszcze raz.

## Ustawienie dźwięku (jednorazowo)

Discord ma grać jednocześnie na twoje słuchawki i na BlackHole, z którego czyta pomocnik.
Gra i reszta systemu dalej grają tylko na słuchawki, więc pomocnik słyszy wyłącznie Discorda.

1. Otwórz **Konfigurator MIDI-Audio** (Audio MIDI Setup; znajdziesz go przez Spotlight).
2. Na dole kliknij **+** → **Utwórz urządzenie wielowyjściowe**.
3. Zaznacz swoje **słuchawki/głośniki** i **BlackHole 2ch**.
   - Jako **urządzenie główne** (Primary Device) wybierz słuchawki.
   - Przy BlackHole zaznacz **Korekcja dryfu** (Drift Correction).
4. W Discordzie wejdź w **Ustawienia → Głos i wideo → Urządzenie wyjściowe** i wybierz **Urządzenie wielowyjściowe**.
5. Sprawdź, czy dźwięk dochodzi. Gdy ktoś mówi na kanale, w Terminalu powinien skakać pasek:

   ```bash
   ./start.command --test-dzwieku
   ```

Przy pierwszym uruchomieniu macOS zapyta, czy **Terminal może używać mikrofonu**. Zgódź się,
bo BlackHole jest widziany jako mikrofon. Jeśli przypadkiem odmówisz, wejdź w Ustawienia systemowe →
Prywatność i ochrona → Mikrofon → Terminal.

Głośności urządzenia wielowyjściowego nie da się zmieniać klawiszami. Reguluj ją suwakiem
„Głośność wyjścia” w Discordzie albo w samym urządzeniu (słuchawki).

## Używanie

1. Uruchom `start.command` (dwuklik w Finderze albo `./start.command` w Terminalu).
   Pierwszy start pobiera modele: Whisper około 1,6 GB i NLLB około 5,5 GB, a potem konwertuje NLLB
   do CTranslate2 (kilka minut). Później start trwa kilkanaście sekund.
2. W Discordzie włącz wtyczkę: **koło zębate → Vencord → Plugins → VcTlumacz**.
3. Wejdź na kanał głosowy. Napisy pokazują się nad dolną częścią okna.

Opcje dopisywane po `./start.command`:

| opcja | co robi |
|---|---|
| `--test-dzwieku` | pasek głośności z BlackHole (sprawdzenie konfiguracji) |
| `--nllb facebook/nllb-200-distilled-600M` | szybszy, trochę słabszy tłumacz, dla M1 albo gdy napisy się spóźniają |
| `--watki 6` | więcej rdzeni dla tłumacza (M Pro/Max) |
| `--pokazuj-polski` | pokazuje też wypowiedzi po polsku |
| `--urzadzenie "nazwa"` | inne urządzenie wejściowe niż BlackHole |
| `--lista-urzadzen` | pokazuje urządzenia wejściowe |
| `--plik nagranie.wav` | test: tłumaczy plik i pokazuje czasy |

## Aktualizacja Vencorda

```bash
./aktualizuj-vencord.command --pull
```

Potem w Discordzie naciśnij Cmd+R.

## Czego się spodziewać

- Szybkość nie była mierzona. Szacuję, że rozpoznanie zajmie 0,3–0,8 s, a tłumaczenie 0,5–1,5 s na zdanie
  (tłumacz działa na procesorze). Pomocnik sam podpowie lżejszy model, jeśli tłumaczenie trwa ponad 1,5 s.
- Pamięć: około 2 GB na Whispera i 1,5 GB na NLLB. Na Macu z 8 GB RAM-u zadziała, ale razem z grą będzie ciasno.
- Komunikat wtyczki „uruchom start.bat” na Macu oznacza `start.command`.
