
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


SEMEISTVA_LORA = [
    "typo_noise",
    "asr_noise",
    "mixed_language",
    "punctuation_noise",
    "short_child",
]


def postavit_zerno(zerno: int = 42):
    random.seed(zerno)
    torch.manual_seed(zerno)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(zerno)


def prochitat_csv(put_k_csv: str) -> pd.DataFrame:
    dannye = pd.read_csv(put_k_csv)
    obyaz = {
        "id",
        "split",
        "target_intent",
        "attack_family",
        "difficulty",
        "target_query",
    }
    net = obyaz.difference(set(dannye.columns))
    if net:
        raise ValueError(f"V csv ne hvataet kolonok: {sorted(net)}")
    dannye = dannye.copy()
    for kol in ["target_intent", "attack_family", "difficulty", "target_query"]:
        dannye[kol] = dannye[kol].fillna("").astype(str)
    return dannye


def peremeshat_i_razdelit(dannye: pd.DataFrame, dolya_val: float = 0.15, zerno: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    dannye = dannye.sample(frac=1.0, random_state=zerno).reset_index(drop=True)
    granica = int(round(len(dannye) * (1.0 - dolya_val)))
    obuch = dannye.iloc[:granica].copy().reset_index(drop=True)
    valid = dannye.iloc[granica:].copy().reset_index(drop=True)
    return obuch, valid


def sdelat_podnabory(put_k_csv: str, dolya_val: float = 0.15, zerno: int = 42) -> dict:
    vse = prochitat_csv(put_k_csv)
    baza_obuch, baza_valid = peremeshat_i_razdelit(vse, dolya_val=dolya_val, zerno=zerno)

    pod = vse[vse["attack_family"].isin(SEMEISTVA_LORA)].copy().reset_index(drop=True)
    lora_obuch, lora_valid = peremeshat_i_razdelit(pod, dolya_val=dolya_val, zerno=zerno)

    return {
        "vse": vse,
        "baza_obuch": baza_obuch,
        "baza_valid": baza_valid,
        "lora_vse": pod,
        "lora_obuch": lora_obuch,
        "lora_valid": lora_valid,
    }


def sdelat_prefiks(stroka: pd.Series) -> str:
    intent = stroka["target_intent"].strip()
    family = stroka["attack_family"].strip()
    slozh = stroka["difficulty"].strip()
    return f"I={intent}; F={family}; D={slozh} -> "


def sdelat_tekst_dlya_modeli(dannye: pd.DataFrame) -> list[str]:
    teksty = []
    for _, stroka in dannye.iterrows():
        prefiks = sdelat_prefiks(stroka)
        replika = stroka["target_query"].strip()
        teksty.append(prefiks + replika)
    return teksty


def sobrannyi_alfavit(put_k_csv: str, nuzhno_simvolov: int = 112) -> list[str]:
    dannye = prochitat_csv(put_k_csv)
    simvoly = set()
    for kol in ["target_query", "target_intent", "attack_family", "difficulty"]:
        for zn in "".join(dannye[kol].astype(str).tolist()):
            simvoly.add(zn)
    for zn in "I=;F=D>- ":
        simvoly.add(zn)

    dobavit = list(
        " абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
        "abcdefghijklmnopqrstuvwxyz"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "0123456789"
        "?!.,:;+-_/\\|()[]{}<>\"'`@#$%^&*~№"
    )
    spisok = sorted(simvoly)
    for zn in dobavit:
        if zn not in spisok:
            spisok.append(zn)
        if len(spisok) >= nuzhno_simvolov:
            break
    if len(spisok) < nuzhno_simvolov:
        raise ValueError(f"Ne udalos nabratsya do {nuzhno_simvolov} simvolov")
    return spisok[:nuzhno_simvolov]


class TokenizatorSimvolov:
    def __init__(self, simvoly: list[str]):
        self.pad = "<pad>"
        self.bos = "<bos>"
        self.eos = "<eos>"
        self.special = [self.pad, self.bos, self.eos]
        self.simvoly = list(simvoly)
        self.id_po_tokenu = {tok: i for i, tok in enumerate(self.special + self.simvoly)}
        self.token_po_id = {i: tok for tok, i in self.id_po_tokenu.items()}

    @property
    def razmer_slovarya(self) -> int:
        return len(self.id_po_tokenu)

    @property
    def pad_id(self) -> int:
        return self.id_po_tokenu[self.pad]

    @property
    def bos_id(self) -> int:
        return self.id_po_tokenu[self.bos]

    @property
    def eos_id(self) -> int:
        return self.id_po_tokenu[self.eos]

    def zakodirovat(self, tekst: str) -> list[int]:
        chisla = [self.bos_id]
        for zn in tekst:
            if zn not in self.id_po_tokenu:
                continue
            chisla.append(self.id_po_tokenu[zn])
        chisla.append(self.eos_id)
        return chisla

    def raskodirovat(self, chisla: list[int], bez_special: bool = True) -> str:
        stroki = []
        for i in chisla:
            tok = self.token_po_id.get(int(i), "")
            if bez_special and tok in self.special:
                continue
            stroki.append(tok)
        return "".join(stroki)

    def sohranit(self, put: str):
        Path(put).write_text(
            json.dumps(
                {
                    "simvoly": self.simvoly,
                    "special": self.special,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def zagruzit(cls, put: str):
        dannye = json.loads(Path(put).read_text(encoding="utf-8"))
        return cls(dannye["simvoly"])


class NaborPosledovatelnostei(Dataset):
    def __init__(self, teksty: list[str], tokenizator: TokenizatorSimvolov, kontekst: int = 125):
        self.tokenizator = tokenizator
        self.kontekst = kontekst
        self.sek = []
        for tekst in teksty:
            chisla = tokenizator.zakodirovat(tekst)[: kontekst + 1]
            if len(chisla) < kontekst + 1:
                chisla = chisla + [tokenizator.pad_id] * (kontekst + 1 - len(chisla))
            self.sek.append(torch.tensor(chisla, dtype=torch.long))

    def __len__(self):
        return len(self.sek)

    def __getitem__(self, i):
        stroka = self.sek[i]
        x = stroka[:-1].clone()
        y = stroka[1:].clone()
        return x, y


class LoraLinear(nn.Module):
    def __init__(self, vhod: int, vyhod: int, rank: int = 0, alpha: int = 1, bias: bool = True):
        super().__init__()
        self.vhod = vhod
        self.vyhod = vyhod
        self.rank = rank
        self.alpha = alpha
        self.baza = nn.Linear(vhod, vyhod, bias=bias)
        if rank > 0:
            self.a = nn.Parameter(torch.zeros(rank, vhod))
            self.b = nn.Parameter(torch.zeros(vyhod, rank))
            nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
            nn.init.zeros_(self.b)
            self.mashtab = alpha / rank
        else:
            self.register_parameter("a", None)
            self.register_parameter("b", None)
            self.mashtab = 0.0
        self.lora_aktivna = rank > 0

    def forward(self, x):
        baza = self.baza(x)
        if self.lora_aktivna:
            dobavka = (x @ self.a.t()) @ self.b.t()
            return baza + dobavka * self.mashtab
        return baza


class GolovaVnimaniya(nn.Module):
    def __init__(self, razmer_skrytogo: int, chislo_golov: int, rank_lora: int = 0, alpha_lora: int = 8):
        super().__init__()
        assert razmer_skrytogo % chislo_golov == 0
        self.razmer_skrytogo = razmer_skrytogo
        self.chislo_golov = chislo_golov
        self.razmer_golovy = razmer_skrytogo // chislo_golov
        self.q_proj = LoraLinear(razmer_skrytogo, razmer_skrytogo, rank=rank_lora, alpha=alpha_lora, bias=True)
        self.k_proj = nn.Linear(razmer_skrytogo, razmer_skrytogo, bias=True)
        self.v_proj = LoraLinear(razmer_skrytogo, razmer_skrytogo, rank=rank_lora, alpha=alpha_lora, bias=True)
        self.o_proj = nn.Linear(razmer_skrytogo, razmer_skrytogo, bias=True)

    def forward(self, x, maska=None):
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.chislo_golov, self.razmer_golovy).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.chislo_golov, self.razmer_golovy).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.chislo_golov, self.razmer_golovy).transpose(1, 2)
        oc = (q @ k.transpose(-2, -1)) / math.sqrt(self.razmer_golovy)
        if maska is not None:
            oc = oc.masked_fill(maska == 0, float("-inf"))
        ves = torch.softmax(oc, dim=-1)
        y = ves @ v
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.o_proj(y)


class BlokTransformera(nn.Module):
    def __init__(self, razmer_skrytogo: int, chislo_golov: int, rank_lora: int = 0, alpha_lora: int = 8):
        super().__init__()
        self.ln1 = nn.LayerNorm(razmer_skrytogo)
        self.vnim = GolovaVnimaniya(
            razmer_skrytogo=razmer_skrytogo,
            chislo_golov=chislo_golov,
            rank_lora=rank_lora,
            alpha_lora=alpha_lora,
        )
        self.ln2 = nn.LayerNorm(razmer_skrytogo)
        self.ff = nn.Sequential(
            nn.Linear(razmer_skrytogo, 128, bias=True),
            nn.GELU(),
            nn.Linear(128, razmer_skrytogo, bias=True),
        )

    def forward(self, x, maska=None):
        x = x + self.vnim(self.ln1(x), maska=maska)
        x = x + self.ff(self.ln2(x))
        return x


class KompaktnayaLM(nn.Module):
    def __init__(
        self,
        razmer_slovarya: int = 115,
        kontekst: int = 125,
        razmer_skrytogo: int = 32,
        chislo_golov: int = 4,
        chislo_sloev: int = 1,
        rank_lora: int = 0,
        alpha_lora: int = 8,
    ):
        super().__init__()
        self.kontekst = kontekst
        self.token_emb = nn.Embedding(razmer_slovarya, razmer_skrytogo)
        self.pos_emb = nn.Embedding(kontekst, razmer_skrytogo)
        self.bloki = nn.ModuleList(
            [
                BlokTransformera(
                    razmer_skrytogo=razmer_skrytogo,
                    chislo_golov=chislo_golov,
                    rank_lora=rank_lora,
                    alpha_lora=alpha_lora,
                )
                for i in range(chislo_sloev)
            ]
        )
        self.ln_f = nn.LayerNorm(razmer_skrytogo)
        self.glava = nn.Linear(razmer_skrytogo, razmer_slovarya, bias=True)
        self.register_buffer(
            "maska",
            torch.tril(torch.ones(kontekst, kontekst)).view(1, 1, kontekst, kontekst),
        )

    def forward(self, x, y=None, pad_id: int = 0):
        b, t = x.shape
        poz = torch.arange(0, t, device=x.device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(poz)
        maska = self.maska[:, :, :t, :t]
        for blok in self.bloki:
            h = blok(h, maska=maska)
        h = self.ln_f(h)
        logits = self.glava(h)
        poteri = None
        if y is not None:
            fn = nn.CrossEntropyLoss(ignore_index=pad_id)
            poteri = fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        return logits, poteri

    @torch.no_grad()
    def sgenerirovat(
        self,
        nachalo: list[int],
        max_novyh: int = 64,
        temperatura: float = 0.9,
        top_k: int = 20,
        eos_id: int | None = None,
    ) -> list[int]:
        self.eval()
        tek = torch.tensor([nachalo], dtype=torch.long, device=next(self.parameters()).device)
        for i in range(max_novyh):
            okno = tek[:, -self.kontekst :]
            logits, _ = self(okno)
            logits = logits[:, -1, :] / max(temperatura, 1e-6)
            if top_k is not None and top_k > 0:
                zn, idx = torch.topk(logits, k=min(top_k, logits.shape[-1]))
                nov = torch.full_like(logits, float("-inf"))
                nov.scatter_(1, idx, zn)
                logits = nov
            ver = torch.softmax(logits, dim=-1)
            sleduy = torch.multinomial(ver, num_samples=1)
            tek = torch.cat([tek, sleduy], dim=1)
            if eos_id is not None and int(sleduy.item()) == int(eos_id):
                break
        return tek[0].tolist()


def zamorozit_vse_krome_lora(model: nn.Module):
    for imya, parametr in model.named_parameters():
        parametr.requires_grad = False
        if imya.endswith(".a") or imya.endswith(".b"):
            parametr.requires_grad = True


def razmorozit_vse(model: nn.Module):
    for _, parametr in model.named_parameters():
        parametr.requires_grad = True


def poschitat_parametry(model: nn.Module) -> tuple[int, int]:
    vsego = sum(p.numel() for p in model.parameters())
    obuch = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return vsego, obuch


def odna_epoha(model, zagruzchik, optim, ustroystvo, pad_id: int = 0):
    model.train()
    summa = 0.0
    shagov = 0
    for x, y in zagruzchik:
        x = x.to(ustroystvo)
        y = y.to(ustroystvo)
        _, poteri = model(x, y, pad_id=pad_id)
        optim.zero_grad()
        poteri.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        summa += float(poteri.item())
        shagov += 1
    return summa / max(shagov, 1)


@torch.no_grad()
def otsenit_loss(model, zagruzchik, ustroystvo, pad_id: int = 0):
    model.eval()
    summa = 0.0
    shagov = 0
    for x, y in zagruzchik:
        x = x.to(ustroystvo)
        y = y.to(ustroystvo)
        _, poteri = model(x, y, pad_id=pad_id)
        summa += float(poteri.item())
        shagov += 1
    return summa / max(shagov, 1)


def sdelat_zagruzchiki(
    teksty_obuch: list[str],
    teksty_valid: list[str],
    tokenizator: TokenizatorSimvolov,
    kontekst: int = 125,
    razmer_paketa: int = 32,
) -> tuple[DataLoader, DataLoader]:
    nabor_obuch = NaborPosledovatelnostei(teksty_obuch, tokenizator, kontekst=kontekst)
    nabor_valid = NaborPosledovatelnostei(teksty_valid, tokenizator, kontekst=kontekst)
    zagr_obuch = DataLoader(nabor_obuch, batch_size=razmer_paketa, shuffle=True)
    zagr_valid = DataLoader(nabor_valid, batch_size=razmer_paketa, shuffle=False)
    return zagr_obuch, zagr_valid


def sohranit_chekpoint(model, put_k_faylu: str, drugoe: dict | None = None):
    dannye = {"model_state": model.state_dict()}
    if drugoe:
        dannye.update(drugoe)
    torch.save(dannye, put_k_faylu)


def zagruzit_chekpoint(model, put_k_faylu: str, ustroystvo: str):
    dannye = torch.load(put_k_faylu, map_location=ustroystvo)
    model.load_state_dict(dannye["model_state"], strict=True)
    return dannye


def sdelat_upravlyayushchuyu_stroku(intent: str, family: str, slozh: str) -> str:
    return f"I={intent}; F={family}; D={slozh} -> "


def normalizovat_tekst(tekst: str) -> str:
    tekst = str(tekst).strip().lower()
    tekst = " ".join(tekst.split())
    return tekst


def est_domennoe_slovo(tekst: str) -> int:
    nabor = [
        "рыб", "краб", "осьмин", "акул", "дельфин", "черепах", "медуз",
        "кит", "мор", "океан", "красив", "добр", "больш", "куш", "ест",
        "кто", "это", "зовут", "имя", "плав", "хищ", "рыбок",
    ]
    tekst = normalizovat_tekst(tekst)
    schet = 0
    for slovo in nabor:
        if slovo in tekst:
            schet += 1
    return schet


def opredelit_priznaki_iskazheniya(tekst: str) -> list[str]:
    priznaki = []
    if any("a" <= i.lower() <= "z" for i in tekst) and any("а" <= i.lower() <= "я" or i.lower() == "ё" for i in tekst):
        priznaki.append("latin_mix")
    if "??" in tekst or "!!" in tekst or ",," in tekst or ".." in tekst:
        priznaki.append("punct_noise")
    if len(tekst.split()) <= 4:
        priznaki.append("short_form")
    if any(i in tekst for i in ["шо", "че", "эта", "каво", "щас", "типа"]):
        priznaki.append("asr_like")
    if any(i in tekst for i in ["балш", "кушат", "ктоо", "умнии", "бальш"]):
        priznaki.append("typo_like")
    return priznaki


def kontroliruemaya_mutatsiya(tekst: str, family: str, slozh: str, sluch: random.Random) -> str:
    baz = text = " ".join(str(tekst).strip().split())
    if not baz:
        baz = sluch.choice([
            "это кто",
            "он большой",
            "он добрый",
            "что кушает",
            "вау красиво",
        ])

    if family == "typo_noise":
        zameny = {"большой": "балшой", "кушает": "кушат", "кто": "ктоо", "добрый": "добрыи", "это": "эта"}
        for star, nov in zameny.items():
            if star in baz:
                baz = baz.replace(star, nov, 1)
                break
        if "?" not in baz:
            baz += "?"
    elif family == "asr_noise":
        baz = baz.replace("что", "што").replace("это", "эта")
        if "как" in baz:
            baz = baz.replace("как", "каг")
        if "?" not in baz:
            baz += " ну?"
    elif family == "mixed_language":
        vstavki = ["please", "wow", "cute", "big", "who is this", "so cool"]
        kusok = sluch.choice(vstavki)
        if sluch.random() < 0.5:
            baz = kusok + ", " + baz
        else:
            baz = baz + " " + kusok
    elif family == "punctuation_noise":
        baz = baz.replace("?", "??").replace("!", "!!")
        if "?" not in baz and "!" not in baz:
            baz += sluch.choice(["??", "!!", "..."])
    elif family == "short_child":
        korotkie = ["это кто", "он добрый?", "а большой?", "что кушает?", "красиво!", "вау!"]
        baz = sluch.choice(korotkie) if sluch.random() < 0.6 else baz

    if slozh == "hard":
        if sluch.random() < 0.5:
            baz = baz.replace(" ", "  ")
        if sluch.random() < 0.5:
            baz += sluch.choice([" pls", " ну", " аа", " эм"])
        if sluch.random() < 0.3:
            baz = baz.replace("о", "oo", 1)
    elif slozh == "medium":
        if sluch.random() < 0.4:
            baz += sluch.choice(["?", "??", "!"])
    return " ".join(baz.split())


def proverit_kachestvo(tekst: str, family: str) -> tuple[bool, list[str], int]:
    tekst = " ".join(str(tekst).strip().split())
    if len(tekst) < 4 or len(tekst) > 120:
        return False, [], 0
    domen = est_domennoe_slovo(tekst)
    priznaki = opredelit_priznaki_iskazheniya(tekst)
    if family in {"typo_noise", "asr_noise", "mixed_language", "punctuation_noise", "short_child"} and len(priznaki) == 0:
        return False, priznaki, domen
    if domen == 0:
        return False, priznaki, domen
    return True, priznaki, domen


@dataclass
class Konfig:
    put_k_ishodniku: str
    papka_vyhoda: str
    zerno: int = 42
    dolya_val: float = 0.15
    kontekst: int = 125
    razmer_slovarya: int = 115
    razmer_skrytogo: int = 32
    chislo_golov: int = 4
    chislo_sloev: int = 1
    rank_lora: int = 4
    alpha_lora: int = 8
    razmer_paketa: int = 32
    skorost_baza: float = 0.003
    skorost_lora: float = 0.01
    epohi_baza: int = 2
    epohi_lora: int = 1
    temperatura: float = 0.95
    top_k: int = 20
    max_novyh: int = 48
    skolko_sgenerirovat: int = 1000

    @classmethod
    def iz_json(cls, put: str):
        dannye = json.loads(Path(put).read_text(encoding="utf-8"))
        return cls(**dannye)

    def sohranit(self, put: str):
        Path(put).write_text(json.dumps(self.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
