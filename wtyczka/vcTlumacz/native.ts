/*
 * VC Tłumacz – część natywna (proces główny Electrona).
 * Discord blokuje połączenia ze strony do localhosta (CSP), więc ruch do
 * pomocnika w Pythonie idzie przez ten moduł.
 */

import { IpcMainInvokeEvent } from "electron";

const DOZWOLONE_POST = new Set(["/mowi", "/reset"]);

function adres(port: number, sciezka: string) {
    const p = Math.trunc(Number(port));
    if (!(p > 0 && p < 65536)) throw new Error("zły port");
    return `http://127.0.0.1:${p}${sciezka}`;
}

export async function pobierzNapisy(_: IpcMainInvokeEvent, port: number, po: number) {
    try {
        const r = await fetch(adres(port, `/napisy?po=${Math.trunc(Number(po)) || 0}`), {
            signal: AbortSignal.timeout(1500)
        });
        return { ok: true as const, dane: await r.json() };
    } catch (e) {
        return { ok: false as const, blad: String(e) };
    }
}

export async function wyslij(_: IpcMainInvokeEvent, port: number, sciezka: string, dane: unknown) {
    if (!DOZWOLONE_POST.has(sciezka)) return { ok: false as const, blad: "niedozwolona ścieżka" };
    try {
        await fetch(adres(port, sciezka), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(dane ?? {}),
            signal: AbortSignal.timeout(1000)
        });
        return { ok: true as const };
    } catch (e) {
        return { ok: false as const, blad: String(e) };
    }
}
