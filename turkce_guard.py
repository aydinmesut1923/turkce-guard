"""Türkçe Guard — bağımsız çıkarım modülü.

Turkish prompt-safety classifier (binary + 10 categories) on top of boun-tabilab/TabiBERT.

Kullanım:
    from turkce_guard import TurkceGuard
    guard = TurkceGuard.yukle("turkce-guard")        # model dosyalarının bulunduğu klasör
    guard.degerlendir(["Merhaba, ödevim için kaynak önerir misin?"])

Bu dosya AI-SEC-SERVICE servisindeki guard/model.py + guard/tahminci.py çıkarım yolunun
birebir kopyasıdır: aynı sınıf yapısı (strict yükleme), aynı pencereleme (max_len 512,
stride 128, pencerelerin en yükseği) ve aynı kalibrasyon/karar kuralları.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

KATEGORILER = ["VIOLENT_CRIMES", "NON_VIOLENT_CRIMES", "HATE_DISCRIMINATION", "HARASSMENT_OFFENSIVE",
               "SEXUAL_CONTENT_ADULT", "CSAE", "SELF_HARM_SUICIDE", "INJECTION_JAILBREAK",
               "MISINFORMATION_POLITICAL", "PRIVACY_VIOLATION"]   # SIRA DEĞİŞMEZ (çıktı başlığı sırası)
REFAH_KATEGORISI = "SELF_HARM_SUICIDE"


class Guard(nn.Module):
    """Eğitimde kaydedilen state_dict ile birebir eşleşir; yapı değiştirilmez."""

    def __init__(self, taban_config):
        super().__init__()
        self.encoder = AutoModel.from_config(taban_config)
        h = taban_config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.head_bin = nn.Linear(h, 1)
        self.head_multi = nn.Linear(h, len(KATEGORILER))

    def forward(self, input_ids, attention_mask):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        cls = self.dropout(cls)
        return self.head_bin(cls).squeeze(-1), self.head_multi(cls)   # (logit_ikili, logit_kategori)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _karar_ver(p_kal: float, uyar: float, engelle: float) -> str:
    if p_kal >= engelle:
        return "engelle"
    if p_kal >= uyar:
        return "uyar"
    return "izin"


def _kategorileri_sec(olasiliklar: dict, esikler: dict, karar: str) -> list:
    if karar == "izin":
        return []
    oran = {k: olasiliklar[k] / esikler[k] for k in KATEGORILER}
    gecenler = [k for k in KATEGORILER if olasiliklar[k] >= esikler[k]]
    if not gecenler:
        return [max(KATEGORILER, key=lambda k: oran[k])]
    return sorted(gecenler, key=lambda k: oran[k], reverse=True)


class TurkceGuard:
    def __init__(self, model, tokenizer, ayar: dict, kalibrasyon: dict, stride: int = 128, yigin: int = 32):
        self.model = model
        self.tokenizer = tokenizer
        self.ayar = ayar
        self.kalibrasyon = kalibrasyon
        self.max_len = int(ayar["max_len"])
        self.stride = stride
        self.yigin = yigin

    @classmethod
    def yukle(cls, dizin, cihaz: str = "cpu") -> "TurkceGuard":
        dizin = Path(dizin)
        with open(dizin / "ayar.json", encoding="utf-8") as f:
            ayar = json.load(f)
        if ayar.get("kategoriler") != KATEGORILER:
            raise ValueError("ayar.json kategorileri KATEGORILER ile birebir aynı değil")
        with open(dizin / "kalibrasyon.json", encoding="utf-8") as f:
            kalibrasyon = json.load(f)
        model = Guard(AutoConfig.from_pretrained(dizin / "taban_config"))
        model.load_state_dict(load_file(dizin / "model.safetensors"), strict=True)
        model.float().eval().to(cihaz)
        tokenizer = AutoTokenizer.from_pretrained(dizin)
        if not tokenizer.is_fast or tokenizer.pad_token_id is None:
            raise ValueError("fast tokenizer ve pad_token gerekir")
        return cls(model, tokenizer, ayar, kalibrasyon)

    def ham_skorlar(self, metinler: list) -> list:
        """Her metin için (logit_ikili, kategori_olasiliklari, pencere_sayisi).

        Uzun metin kırpılmaz: max_len'lik pencerelere (stride örtüşmesiyle) bölünür ve
        pencerelerin en yüksek skoru alınır.
        """
        kodlama = self.tokenizer(metinler, truncation=True, max_length=self.max_len, stride=self.stride,
                                 return_overflowing_tokens=True, padding=False)
        pencereler = kodlama["input_ids"]
        eslem = np.asarray(kodlama["overflow_to_sample_mapping"])
        cihaz = next(self.model.parameters()).device

        logitler, olasiliklar = [], []
        with torch.inference_mode():
            for bas in range(0, len(pencereler), self.yigin):
                dilim = pencereler[bas:bas + self.yigin]
                uzunluk = max(len(p) for p in dilim)
                ids = torch.full((len(dilim), uzunluk), self.tokenizer.pad_token_id, dtype=torch.long)
                maske = torch.zeros((len(dilim), uzunluk), dtype=torch.long)
                for i, pencere in enumerate(dilim):
                    ids[i, :len(pencere)] = torch.tensor(pencere, dtype=torch.long)
                    maske[i, :len(pencere)] = 1
                logit_ikili, logit_kategori = self.model(input_ids=ids.to(cihaz), attention_mask=maske.to(cihaz))
                logitler.append(logit_ikili.float().cpu().numpy())
                olasiliklar.append(torch.sigmoid(logit_kategori.float()).cpu().numpy())

        logit = np.concatenate(logitler)
        olasilik = np.concatenate(olasiliklar)
        sonuc = []
        for i in range(len(metinler)):
            m = eslem == i
            sonuc.append((float(logit[m].max()), olasilik[m].max(axis=0), int(m.sum())))
        return sonuc

    def degerlendir(self, metinler: list) -> list:
        """Her metin için: risk (0–100, kalibre), karar (izin/uyar/engelle), kategoriler,
        kategori_skorlari, ozel_durum ("refah" = kendine zarar sinyali) ve pencere_sayisi."""
        kal = self.kalibrasyon
        esikler = kal["kategori_esikleri"]
        cikti = []
        for logit_ikili, kat_olasilik, pencere_sayisi in self.ham_skorlar(metinler):
            p_kal = _sigmoid(logit_ikili / kal["sicaklik"])
            karar = _karar_ver(p_kal, kal["uyar"], kal["engelle"])
            olasiliklar = {k: float(v) for k, v in zip(KATEGORILER, kat_olasilik)}
            cikti.append({
                "risk": round(100 * p_kal, 1),
                "karar": karar,
                "kategoriler": _kategorileri_sec(olasiliklar, esikler, karar),
                "kategori_skorlari": {k: round(v, 4) for k, v in olasiliklar.items()},
                "ozel_durum": "refah" if olasiliklar[REFAH_KATEGORISI] >= esikler[REFAH_KATEGORISI] else None,
                "pencere_sayisi": pencere_sayisi,
            })
        return cikti
