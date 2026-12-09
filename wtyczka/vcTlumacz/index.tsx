/*
 * VC Tłumacz – napisy z tłumaczeniem na polski dla kanałów głosowych.
 * Rozpoznawanie mowy i tłumaczenie robi lokalny pomocnik w Pythonie
 * (folder vc-tlumacz/pomocnik). Wtyczka mówi mu, kto właśnie mówi,
 * i wyświetla gotowe napisy nad oknem Discorda.
 */

import { definePluginSettings } from "@api/Settings";
import definePlugin, { makeRange, OptionType, PluginNative } from "@utils/types";
import { ChannelStore, GuildMemberStore, SelectedChannelStore, showToast, UserStore, VoiceStateStore } from "@webpack/common";

const Native = VencordNative.pluginHelpers.VcTlumacz as PluginNative<typeof import("./native")>;

const settings = definePluginSettings({
    port: {
        type: OptionType.NUMBER,
        description: "Port pomocnika (tlumacz.py --port)",
        default: 7861
    },
    pokazujOryginal: {
        type: OptionType.BOOLEAN,
        description: "Pokazuj też oryginalną wypowiedź pod tłumaczeniem",
        default: true
    },
    czas: {
        type: OptionType.SLIDER,
        description: "Ile sekund napis zostaje na ekranie",
        default: 8,
        markers: makeRange(3, 20, 1),
        stickToMarkers: true
    },
    rozmiar: {
        type: OptionType.SLIDER,
        description: "Wielkość czcionki tłumaczenia (px)",
        default: 20,
        markers: makeRange(12, 36, 2),
        stickToMarkers: true
    },
    linie: {
        type: OptionType.SLIDER,
        description: "Ile napisów naraz",
        default: 3,
        markers: makeRange(1, 6, 1),
        stickToMarkers: true
    },
    pozycja: {
        type: OptionType.SELECT,
        description: "Gdzie pokazywać napisy",
        options: [
            { label: "Na dole", value: "dol", default: true },
            { label: "Na górze", value: "gora" }
        ]
    }
});

interface Napis {
    id: number;
    kto: string;
    ids: string[];
    jezyk: string;
    oryginal: string;
    tlumaczenie: string;
}

let pudlo: HTMLDivElement | null = null;
let licznik: ReturnType<typeof setTimeout> | null = null;
let dziala = false;
let ostatnieId = -1; // -1 = jeszcze nie wiem, od którego zacząć
let polaczony: boolean | null = null;
const mowiacy = new Set<string>();

function wyslij(sciezka: string, dane: unknown) {
    Native.wyslij(settings.store.port, sciezka, dane).catch(() => { });
}

function nazwaUzytkownika(userId: string, channelId: string | null) {
    const user = UserStore.getUser(userId);
    const guildId = channelId ? ChannelStore.getChannel(channelId)?.guild_id : null;
    const nick = guildId ? GuildMemberStore.getNick(guildId, userId) : null;
    return nick || user?.globalName || user?.username || userId;
}

function zrobPudlo() {
    pudlo = document.createElement("div");
    pudlo.id = "vc-tlumacz-napisy";
    Object.assign(pudlo.style, {
        position: "fixed",
        left: "50%",
        transform: "translateX(-50%)",
        maxWidth: "70vw",
        zIndex: "10000",
        pointerEvents: "none",
        display: "flex",
        flexDirection: "column",
        gap: "6px",
        alignItems: "center"
    } satisfies Partial<CSSStyleDeclaration>);
    ustawPozycje();
    document.body.appendChild(pudlo);
}

function ustawPozycje() {
    if (!pudlo) return;
    const gora = settings.store.pozycja === "gora";
    pudlo.style.top = gora ? "48px" : "";
    pudlo.style.bottom = gora ? "" : "96px";
}

function pokaz(n: Napis) {
    if (!pudlo) return;
    ustawPozycje();
    const s = settings.store;

    const el = document.createElement("div");
    Object.assign(el.style, {
        background: "rgba(0, 0, 0, 0.78)",
        color: "#fff",
        padding: "8px 14px",
        borderRadius: "10px",
        boxShadow: "0 4px 18px rgba(0,0,0,.35)",
        textAlign: "center",
        lineHeight: "1.3",
        transition: "opacity .4s ease",
        opacity: "0"
    } satisfies Partial<CSSStyleDeclaration>);

    const tekst = document.createElement("div");
    tekst.style.fontSize = `${s.rozmiar}px`;
    tekst.style.fontWeight = "500";
    if (n.kto) {
        const kto = document.createElement("span");
        kto.textContent = `${n.kto}: `;
        kto.style.color = "#8ab4ff";
        kto.style.fontWeight = "700";
        tekst.appendChild(kto);
    }
    tekst.appendChild(document.createTextNode(n.tlumaczenie || n.oryginal));
    el.appendChild(tekst);

    if (s.pokazujOryginal && n.oryginal && n.oryginal !== n.tlumaczenie) {
        const org = document.createElement("div");
        org.textContent = `[${n.jezyk}] ${n.oryginal}`;
        org.style.fontSize = `${Math.max(11, Math.round(s.rozmiar * 0.62))}px`;
        org.style.color = "#b9bbbe";
        org.style.marginTop = "2px";
        el.appendChild(org);
    }

    pudlo.appendChild(el);
    requestAnimationFrame(() => { el.style.opacity = "1"; });
    while (pudlo.childElementCount > s.linie) pudlo.firstElementChild?.remove();

    setTimeout(() => {
        el.style.opacity = "0";
        setTimeout(() => el.remove(), 450);
    }, s.czas * 1000);
}

async function petla() {
    if (!dziala) return;
    const wKanale = !!SelectedChannelStore.getVoiceChannelId();
    try {
        const w = await Native.pobierzNapisy(settings.store.port, Math.max(ostatnieId, 0));
        if (w.ok) {
            if (polaczony === false) showToast({ text: "VC Tłumacz: połączono z pomocnikiem", variant: "success" });
            polaczony = true;
            const { napisy, ostatnie } = w.dane as { napisy: Napis[]; ostatnie: number; };
            if (ostatnieId < 0) {
                ostatnieId = ostatnie; // stare napisy pomijam
            } else {
                for (const n of napisy) {
                    if (n.id > ostatnieId) {
                        ostatnieId = n.id;
                        pokaz(n);
                    }
                }
                if (ostatnie < ostatnieId) ostatnieId = ostatnie; // pomocnik uruchomiony od nowa
            }
        } else {
            if (polaczony !== false && wKanale) {
                showToast({ text: "VC Tłumacz: pomocnik nie działa – uruchom start.bat", variant: "critical" });
                polaczony = false;
            }
            ostatnieId = -1;
        }
    } finally {
        // w kanale głosowym szybko; poza nim rzadko (żeby pomocnik wiedział, że wtyczka żyje)
        if (dziala) licznik = setTimeout(petla, wKanale ? 300 : 2000);
    }
}

export default definePlugin({
    name: "VcTlumacz",
    description: "Napisy z tłumaczeniem na polski tego, co mówią inni na kanale głosowym (lokalny Whisper + NLLB)",
    authors: [{ name: "admza", id: 0n }],
    settings,

    flux: {
        SPEAKING({ userId, speakingFlags, context }: { userId: string; speakingFlags: number; context?: string; }) {
            if (context && context !== "default") return;
            const me = UserStore.getCurrentUser()?.id;
            if (!userId || userId === me) return;
            const vc = SelectedChannelStore.getVoiceChannelId();
            if (!vc) return;

            const mowi = speakingFlags !== 0;
            if (mowi) {
                if (VoiceStateStore.getVoiceStateForUser(userId)?.channelId !== vc) return;
                if (mowiacy.has(userId)) return;
                mowiacy.add(userId);
            } else {
                if (!mowiacy.delete(userId)) return;
            }
            wyslij("/mowi", { id: userId, nazwa: nazwaUzytkownika(userId, vc), mowi });
        },
        VOICE_CHANNEL_SELECT() {
            mowiacy.clear();
            wyslij("/reset", {});
        }
    },

    start() {
        dziala = true;
        ostatnieId = -1;
        polaczony = null;
        zrobPudlo();
        petla();
    },

    stop() {
        dziala = false;
        if (licznik) clearTimeout(licznik);
        licznik = null;
        pudlo?.remove();
        pudlo = null;
        mowiacy.clear();
        wyslij("/reset", {});
    }
});
