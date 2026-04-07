
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from obshie_funkcii import (
    KompaktnayaLM,
    Konfig,
    TokenizatorSimvolov,
    opredelit_priznaki_iskazheniya,
    postavit_zerno,
    prochitat_csv,
    sdelat_tekst_dlya_modeli,
    sdelat_upravlyayushchuyu_stroku,
    sdelat_zagruzchiki,
    otsenit_loss,
    zagruzit_chekpoint,
)


@torch.no_grad()
def poluchit_prodolzhenie(model, tokenizator, prefiks, konfig, ustroystvo):
    nachalo = tokenizator.zakodirovat(prefiks)[:-1]
    chisla = model.sgenerirovat(
        nachalo=nachalo,
        max_novyh=konfig.max_novyh,
        temperatura=0.9,
        top_k=20,
        eos_id=tokenizator.eos_id,
    )
    tekst = tokenizator.raskodirovat(chisla)
    if "->" in tekst:
        tekst = tekst.split("->", 1)[1]
    return " ".join(tekst.strip().split())


def glavnoe():
    parser = argparse.ArgumentParser()
    parser.add_argument("--konfig", required=True)
    args = parser.parse_args()

    konfig = Konfig.iz_json(args.konfig)
    postavit_zerno(konfig.zerno)

    papka = Path(konfig.papka_vyhoda)
    ustroystvo = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizator = TokenizatorSimvolov.zagruzit(str(papka / "tokenizator.json"))

    model_baza = KompaktnayaLM(
        razmer_slovarya=tokenizator.razmer_slovarya,
        kontekst=konfig.kontekst,
        razmer_skrytogo=konfig.razmer_skrytogo,
        chislo_golov=konfig.chislo_golov,
        chislo_sloev=konfig.chislo_sloev,
        rank_lora=0,
        alpha_lora=konfig.alpha_lora,
    ).to(ustroystvo)
    zagruzit_chekpoint(model_baza, str(papka / "baza_model.pt"), ustroystvo)

    model_lora = KompaktnayaLM(
        razmer_slovarya=tokenizator.razmer_slovarya,
        kontekst=konfig.kontekst,
        razmer_skrytogo=konfig.razmer_skrytogo,
        chislo_golov=konfig.chislo_golov,
        chislo_sloev=konfig.chislo_sloev,
        rank_lora=konfig.rank_lora,
        alpha_lora=konfig.alpha_lora,
    ).to(ustroystvo)
    zagruzit_chekpoint(model_lora, str(papka / "lora_model.pt"), ustroystvo)

    lora_valid = prochitat_csv(str(papka / "lora_valid.csv"))
    teksty_valid = sdelat_tekst_dlya_modeli(lora_valid)
    _, zagr_valid = sdelat_zagruzchiki(
        teksty_valid,
        teksty_valid,
        tokenizator,
        kontekst=konfig.kontekst,
        razmer_paketa=konfig.razmer_paketa,
    )

    baza_loss = otsenit_loss(model_baza, zagr_valid, ustroystvo, pad_id=tokenizator.pad_id)
    lora_loss = otsenit_loss(model_lora, zagr_valid, ustroystvo, pad_id=tokenizator.pad_id)

    generated = pd.read_csv(papka / "adversarial_generated.csv")
    sr_domen = round(float(generated["domain_score"].mean()), 4)
    sr_priz = round(float(generated["distortion_features"].fillna("").apply(lambda x: 0 if not str(x).strip() else len(str(x).split(","))).mean()), 4)
    dublikatov = int(generated["generated_query"].str.lower().duplicated().sum())

    met = {
        "base_val_loss_na_lora_valid": round(float(baza_loss), 4),
        "lora_val_loss_na_lora_valid": round(float(lora_loss), 4),
        "avg_domain_score_final_dataset": sr_domen,
        "avg_distortion_features_per_row": sr_priz,
        "exact_duplicates_after_filter": dublikatov,
        "final_rows": int(len(generated)),
    }
    Path(papka / "metriki.json").write_text(json.dumps(met, ensure_ascii=False, indent=2), encoding="utf-8")

    primery = [
        ("SIZE", "typo_noise", "medium"),
        ("FOOD", "asr_noise", "medium"),
        ("IDENTIFICATION", "mixed_language", "medium"),
        ("REACTION", "punctuation_noise", "medium"),
        ("CHARACTER", "short_child", "medium"),
    ]
    primeri = []
    for i, (intent, family, slozh) in enumerate(primery, start=1):
        prefiks = sdelat_upravlyayushchuyu_stroku(intent, family, slozh)
        do = poluchit_prodolzhenie(model_baza, tokenizator, prefiks, konfig, ustroystvo)
        posle = poluchit_prodolzhenie(model_lora, tokenizator, prefiks, konfig, ustroystvo)
        primeri.append(
            {
                "id": i,
                "intent": intent,
                "attack_family": family,
                "difficulty": slozh,
                "before_lora": do,
                "after_lora": posle,
            }
        )
    pd.DataFrame(primeri).to_csv(papka / "primery_do_i_posle.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(met, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    glavnoe()
