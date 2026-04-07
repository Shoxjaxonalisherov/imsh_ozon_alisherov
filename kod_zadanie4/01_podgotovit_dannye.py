
import argparse
from pathlib import Path

import pandas as pd

from obshie_funkcii import (
    Konfig,
    postavit_zerno,
    sdelat_podnabory,
    sobrannyi_alfavit,
    TokenizatorSimvolov,
)


def glavnoe():
    parser = argparse.ArgumentParser()
    parser.add_argument("--konfig", required=True)
    args = parser.parse_args()

    konfig = Konfig.iz_json(args.konfig)
    postavit_zerno(konfig.zerno)

    papka = Path(konfig.papka_vyhoda)
    papka.mkdir(parents=True, exist_ok=True)

    podnabory = sdelat_podnabory(
        put_k_csv=konfig.put_k_ishodniku,
        dolya_val=konfig.dolya_val,
        zerno=konfig.zerno,
    )

    alfavit = sobrannyi_alfavit(konfig.put_k_ishodniku, nuzhno_simvolov=konfig.razmer_slovarya - 3)
    tokenizator = TokenizatorSimvolov(alfavit)
    tokenizator.sohranit(str(papka / "tokenizator.json"))

    podnabory["baza_obuch"].to_csv(papka / "baza_obuch.csv", index=False, encoding="utf-8-sig")
    podnabory["baza_valid"].to_csv(papka / "baza_valid.csv", index=False, encoding="utf-8-sig")
    podnabory["lora_obuch"].to_csv(papka / "lora_obuch.csv", index=False, encoding="utf-8-sig")
    podnabory["lora_valid"].to_csv(papka / "lora_valid.csv", index=False, encoding="utf-8-sig")

    itog = pd.DataFrame(
        [
            ["vocab_size", tokenizator.razmer_slovarya],
            ["kontekst", konfig.kontekst],
            ["baza_obuch", len(podnabory["baza_obuch"])],
            ["baza_valid", len(podnabory["baza_valid"])],
            ["lora_vsego", len(podnabory["lora_vse"])],
            ["lora_obuch", len(podnabory["lora_obuch"])],
            ["lora_valid", len(podnabory["lora_valid"])],
        ],
        columns=["pokazatel", "znachenie"],
    )
    itog.to_csv(papka / "svodka_podgotovki.csv", index=False, encoding="utf-8-sig")

    print("Podgotovka zavershena")
    print(itog.to_string(index=False))


if __name__ == "__main__":
    glavnoe()
