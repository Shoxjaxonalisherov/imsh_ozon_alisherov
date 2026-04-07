
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from obshie_funkcii import (
    KompaktnayaLM,
    Konfig,
    TokenizatorSimvolov,
    postavit_zerno,
    poschitat_parametry,
    prochitat_csv,
    razmorozit_vse,
    sdelat_tekst_dlya_modeli,
    sdelat_zagruzchiki,
    odna_epoha,
    otsenit_loss,
    sohranit_chekpoint,
    zagruzit_chekpoint,
    zamorozit_vse_krome_lora,
)


def glavnoe():
    parser = argparse.ArgumentParser()
    parser.add_argument("--konfig", required=True)
    args = parser.parse_args()

    konfig = Konfig.iz_json(args.konfig)
    postavit_zerno(konfig.zerno)

    papka = Path(konfig.papka_vyhoda)
    papka.mkdir(parents=True, exist_ok=True)

    ustroystvo = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizator = TokenizatorSimvolov.zagruzit(str(papka / "tokenizator.json"))

    baza_obuch = prochitat_csv(str(papka / "baza_obuch.csv"))
    baza_valid = prochitat_csv(str(papka / "baza_valid.csv"))
    lora_obuch = prochitat_csv(str(papka / "lora_obuch.csv"))
    lora_valid = prochitat_csv(str(papka / "lora_valid.csv"))

    teksty_baza_obuch = sdelat_tekst_dlya_modeli(baza_obuch)
    teksty_baza_valid = sdelat_tekst_dlya_modeli(baza_valid)
    teksty_lora_obuch = sdelat_tekst_dlya_modeli(lora_obuch)
    teksty_lora_valid = sdelat_tekst_dlya_modeli(lora_valid)

    zagr_baza_obuch, zagr_baza_valid = sdelat_zagruzchiki(
        teksty_baza_obuch,
        teksty_baza_valid,
        tokenizator,
        kontekst=konfig.kontekst,
        razmer_paketa=konfig.razmer_paketa,
    )
    zagr_lora_obuch, zagr_lora_valid = sdelat_zagruzchiki(
        teksty_lora_obuch,
        teksty_lora_valid,
        tokenizator,
        kontekst=konfig.kontekst,
        razmer_paketa=konfig.razmer_paketa,
    )

    model_baza = KompaktnayaLM(
        razmer_slovarya=tokenizator.razmer_slovarya,
        kontekst=konfig.kontekst,
        razmer_skrytogo=konfig.razmer_skrytogo,
        chislo_golov=konfig.chislo_golov,
        chislo_sloev=konfig.chislo_sloev,
        rank_lora=0,
        alpha_lora=konfig.alpha_lora,
    ).to(ustroystvo)

    razmorozit_vse(model_baza)
    opt_baza = torch.optim.AdamW(model_baza.parameters(), lr=konfig.skorost_baza)
    zhurnal = []

    for i in range(konfig.epohi_baza):
        train_loss = odna_epoha(model_baza, zagr_baza_obuch, opt_baza, ustroystvo, pad_id=tokenizator.pad_id)
        val_loss = otsenit_loss(model_baza, zagr_baza_valid, ustroystvo, pad_id=tokenizator.pad_id)
        zhurnal.append(
            {
                "stage": "base",
                "epoch": i + 1,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
            }
        )
        print(f"base epoch={i+1} train={train_loss:.4f} val={val_loss:.4f}")

    sohranit_chekpoint(
        model_baza,
        str(papka / "baza_model.pt"),
        {
            "tokenizator": str(papka / "tokenizator.json"),
        },
    )

    model_lora = KompaktnayaLM(
        razmer_slovarya=tokenizator.razmer_slovarya,
        kontekst=konfig.kontekst,
        razmer_skrytogo=konfig.razmer_skrytogo,
        chislo_golov=konfig.chislo_golov,
        chislo_sloev=konfig.chislo_sloev,
        rank_lora=konfig.rank_lora,
        alpha_lora=konfig.alpha_lora,
    ).to(ustroystvo)

    baza_sost = torch.load(str(papka / "baza_model.pt"), map_location=ustroystvo)["model_state"]
    model_lora.load_state_dict(baza_sost, strict=False)
    zamorozit_vse_krome_lora(model_lora)

    opt_lora = torch.optim.AdamW(
        [p for p in model_lora.parameters() if p.requires_grad],
        lr=konfig.skorost_lora,
    )

    for i in range(konfig.epohi_lora):
        train_loss = odna_epoha(model_lora, zagr_lora_obuch, opt_lora, ustroystvo, pad_id=tokenizator.pad_id)
        val_loss = otsenit_loss(model_lora, zagr_lora_valid, ustroystvo, pad_id=tokenizator.pad_id)
        zhurnal.append(
            {
                "stage": "lora",
                "epoch": i + 1,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
            }
        )
        print(f"lora epoch={i+1} train={train_loss:.4f} val={val_loss:.4f}")

    sohranit_chekpoint(
        model_lora,
        str(papka / "lora_model.pt"),
        {
            "tokenizator": str(papka / "tokenizator.json"),
        },
    )

    vsego_baza, obuch_baza = poschitat_parametry(model_baza)
    vsego_lora, obuch_lora = poschitat_parametry(model_lora)

    pd.DataFrame(zhurnal).to_csv(papka / "training_log.csv", index=False, encoding="utf-8-sig")

    metad = {
        "arhitektura": "Compact decoder-only transformer",
        "sloi": konfig.chislo_sloev,
        "golovy": konfig.chislo_golov,
        "embedding": konfig.razmer_skrytogo,
        "kontekst": konfig.kontekst,
        "slovar": tokenizator.razmer_slovarya,
        "parametry_bazy_vsego": vsego_baza,
        "parametry_modeli_s_lora": vsego_lora,
        "parametry_lora_obuchaemye": obuch_lora,
        "dolya_lora_v_proc": round(obuch_lora * 100.0 / max(vsego_lora, 1), 2),
        "lora_rank": konfig.rank_lora,
        "lora_alpha": konfig.alpha_lora,
        "target_moduli": ["q_proj", "v_proj"],
        "ustroystvo": ustroystvo,
    }
    Path(papka / "parametry_modeli.json").write_text(
        json.dumps(metad, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metad, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    glavnoe()
