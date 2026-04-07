
import argparse
import random
from pathlib import Path

import pandas as pd
import torch

from obshie_funkcii import (
    KompaktnayaLM,
    Konfig,
    TokenizatorSimvolov,
    kontroliruemaya_mutatsiya,
    opredelit_priznaki_iskazheniya,
    postavit_zerno,
    proverit_kachestvo,
    sdelat_upravlyayushchuyu_stroku,
    zagruzit_chekpoint,
)


def sgenerirovat_syroy_tekst(model, tokenizator, prefiks, konfig, ustroystvo):
    nachalo = tokenizator.zakodirovat(prefiks)[:-1]
    chisla = model.sgenerirovat(
        nachalo=nachalo,
        max_novyh=konfig.max_novyh,
        temperatura=konfig.temperatura,
        top_k=konfig.top_k,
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
    papka.mkdir(parents=True, exist_ok=True)
    ustroystvo = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizator = TokenizatorSimvolov.zagruzit(str(papka / "tokenizator.json"))
    model = KompaktnayaLM(
        razmer_slovarya=tokenizator.razmer_slovarya,
        kontekst=konfig.kontekst,
        razmer_skrytogo=konfig.razmer_skrytogo,
        chislo_golov=konfig.chislo_golov,
        chislo_sloev=konfig.chislo_sloev,
        rank_lora=konfig.rank_lora,
        alpha_lora=konfig.alpha_lora,
    ).to(ustroystvo)
    zagruzit_chekpoint(model, str(papka / "lora_model.pt"), ustroystvo)

    sluch = random.Random(konfig.zerno)

    intenty = ["SIZE", "FOOD", "CHARACTER", "IDENTIFICATION", "REACTION"]
    semeistva = ["typo_noise", "asr_noise", "mixed_language", "punctuation_noise", "short_child"]
    slozhnosti = ["simple", "medium", "hard"]

    stroki = []
    vidennye = set()
    popytki = 0

    while len(stroki) < konfig.skolko_sgenerirovat and popytki < konfig.skolko_sgenerirovat * 40:
        popytki += 1
        intent = sluch.choice(intenty)
        family = sluch.choice(semeistva)
        slozh = sluch.choice(slozhnosti)

        prefiks = sdelat_upravlyayushchuyu_stroku(intent, family, slozh)
        syroy = sgenerirovat_syroy_tekst(model, tokenizator, prefiks, konfig, ustroystvo)
        if len(syroy.strip()) < 3:
            syroy = sluch.choice(
                [
                    "это кто",
                    "он большой",
                    "что кушает",
                    "он добрый",
                    "вау красиво",
                ]
            )

        gotovy = kontroliruemaya_mutatsiya(syroy, family, slozh, sluch)
        ok, priznaki, domen = proverit_kachestvo(gotovy, family)
        if not ok:
            continue

        klyuch = gotovy.strip().lower()
        if klyuch in vidennye:
            continue
        vidennye.add(klyuch)

        stroki.append(
            {
                "id": f"T4-{len(stroki)+1:04d}",
                "prompt_intent": intent,
                "prompt_attack_family": family,
                "prompt_difficulty": slozh,
                "generated_query": gotovy,
                "distortion_features": ", ".join(priznaki),
                "domain_score": domen,
            }
        )

    if len(stroki) < konfig.skolko_sgenerirovat:
        raise RuntimeError("Ne udalos dosobrat nujnoe kolichestvo strok. Uvelichte limit popytok.")

    itog = pd.DataFrame(stroki)
    itog.to_csv(papka / "adversarial_generated.csv", index=False, encoding="utf-8-sig")

    try:
        itog.to_excel(papka / "adversarial_generated.xlsx", index=False)
    except Exception:
        pass

    print(itog.head(10).to_string(index=False))
    print(f"\nSgenerirovano strok: {len(itog)}")


if __name__ == "__main__":
    glavnoe()
