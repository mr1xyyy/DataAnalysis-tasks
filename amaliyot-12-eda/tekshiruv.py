"""
Amaliyot 12 («Kalit» agentligi, EDA) -- avtomatik tekshiruv moduli.

Notebook ichida:
    from tekshiruv import tekshir, natija
    tekshir('1.1', n_qator, n_tuman)    # har topshiriqdan keyin
    natija()                            # oxirida -- umumiy natija

Bu faylni o'zgartirmang. To'g'ri javoblar faylda ochiq holda emas, faqat SHA-256 xesh ko'rinishida saqlangan.
"""
import hashlib

import numpy as np
import pandas as pd

_TUZ = 'DA-amaliyot12-eda-2026'

BALL = {
    '1.1': 8,
    '1.2': 8,
    '2.1': 8,
    '2.2': 8,
    '3.1': 8,
    '3.2': 8,
    '4.1': 8,
    '4.2': 8,
    '5.1': 8,
    '5.2': 8,
}
SAVOL_BALL = 20
_JAVOBLAR = {
    '1.1': 'd590060032dcc3693d03f14f4944f092c875457fa6ca30ecd9054de142d288a4',
    '1.2': '535d3f642ad23e5590f2db76c75fc71514368fe268989c6293c05f23f82b5f53',
    '2.1': 'af9fc21850f0b207a2b8c808f4eca78348f660e339082b7ed9f29dc586451e8d',
    '2.2': '6f8cc426c4abe06116e830279fd52c89baac171f0f08d9f107290f63033425cc',
    '3.1': '79ca8c93cd83251f35d3a3970c5b8c1dbe8c0aca03f6d4d4038defa4f0f20c2e',
    '3.2': '138f48b12cde77ec4b887c8679904aff19b029508d372e5f43205db3e14688f8',
    '4.1': 'b98252845db5c6fb4ea5f7b19d3d5f97cffab00d744187fe3b6d59045786772e',
    '4.2': '33375f5ced8afb4ebd47c51f234dead44acaa6b660a3d05f08b0da76c2b1c40b',
    '5.1': 'e6c5b24ae5404b999eb43d929fe3576e2238e117d8f32cbe9a08e46779209ba0',
    '5.2': '21e39857a8e7ccb41f466e8129aad1846128328ff4c69d5088aa2e97aec63369',
}
_MASLAHAT = {
    '1.1': "df = pd.read_csv('kvartiralar.csv'); n_qator = len(df); n_tuman = df['tuman'].nunique()",
    '1.2': "narx_ortacha = df['narx'].mean(); narx_mediana = df['narx'].median()",
    '2.1': "q1 = df['narx'].quantile(0.25); q3 = df['narx'].quantile(0.75); yuqori_chegara = q3 + 1.5 * (q3 - q1); outlier_soni = (df['narx'] > yuqori_chegara).sum()",
    '2.2': "toza = df[df['narx'] <= yuqori_chegara].copy()",
    '3.1': "r_xom = df['maydon'].corr(df['narx']); r_toza = toza['maydon'].corr(toza['narx'])",
    '3.2': "tuman_narx = toza.groupby('tuman')['narx'].median().sort_values(ascending=False); eng_qimmat_tuman = tuman_narx.index[0]",
    '4.1': "toza['kv_narx'] = toza['narx'] * 1000 / toza['maydon']; kv_tuman = toza.groupby('tuman')['kv_narx'].mean().sort_values(ascending=False); eng_qimmat_kv_tuman = kv_tuman.index[0]",
    '4.2': 'toza[\'maydon_toifa\'] = pd.cut(toza[\'maydon\'], bins=[0, 45, 65, 85, np.inf], labels=[\'kichik\', "o\'rta", \'katta\', \'juda katta\']); toifa_soni = toza[\'maydon_toifa\'].value_counts()',
    '5.1': 'toza[\'holat_kod\'] = toza[\'holat\'].map({"ta\'mirsiz": 0, "o\'rta": 1, \'evro\': 2}); tuman_ohe = pd.get_dummies(toza[\'tuman\'], dtype=int)',
    '5.2': "toza['maydon_mm'] = (toza['maydon'] - toza['maydon'].min()) / (toza['maydon'].max() - toza['maydon'].min()); toza['narx_z'] = (toza['narx'] - toza['narx'].mean()) / toza['narx'].std()",
}
_XABAR = {
    '1.2': 'd0709df61a289fbeb7ce0e7ffc52bef693b97901ee71666ced0dd0463d9ba0e075622a3423cf34c594d84f82bb05a4b7b0fdf74226d6e0564e1f89ae17806021885a873885aad3d77955618cb9c69e3725f207355af96256269ec072b74e52206f4cf54609e64684e5b49fcc',
    '2.2': 'babb364be9974fbc0f60e5fc623971ebd7bf7e557f3b28f5e347280c940805092267507538b5fa718436f7deaf1a7e2d51e0e57e7653377392348f9eec23d1b8d330cd6a40d4ba2e80b7cf0c4868dba2b046f91ea6f17dacc8c4e596ecb8394c566d009149adb4',
    '5.2': '221fe9297d4a1d8c20bbc1f8cff63a57b13f8705d59d164f7be00c6df88df1638fa4364290e1bd49bebd04c1d67848a0aaab3a12e5b8dc44b33e8a1e39c89f623f00b056cb55489d004104d180c51e32b88da5',
}

_holat = {}


class _Xato(Exception):
    """Natija tuzilishidagi xato -- talabaga tushunarli xabar bilan."""


def _xesh(vazifa, kanon):
    return hashlib.sha256(f"{_TUZ}|{vazifa}|{kanon}".encode("utf-8")).hexdigest()


def _oqim(vazifa, kanon, n):
    kalit, i = b"", 0
    while len(kalit) < n:
        kalit += hashlib.sha256(f"{_TUZ}#{vazifa}#{kanon}#{i}".encode("utf-8")).digest()
        i += 1
    return kalit[:n]


def _shifrla(matn, vazifa, kanon):
    b = matn.encode("utf-8")
    return bytes(x ^ y for x, y in zip(b, _oqim(vazifa, kanon, len(b)))).hex()


def _och(hexmatn, vazifa, kanon):
    b = bytes.fromhex(hexmatn)
    return bytes(x ^ y for x, y in zip(b, _oqim(vazifa, kanon, len(b)))).decode("utf-8", "replace")


_SILJISH = 0     # yaxlitlash chegarasidagi juda kichik farqlar (kutubxona versiyalari) uchun


def _r(x, n=0):
    """Sonni n xonagacha yaxlitlangan satrga aylantiradi."""
    v = float(x) + _SILJISH * 10 ** (-n) * 1e-3
    if n == 0:
        return str(int(round(v)))
    s = f"{v:.{n}f}"
    return "0." + "0" * n if s.startswith("-0.") and float(s) == 0 else s


def _g(x, n=3):
    """Juda kichik p-qiymatlar uchun: n ta muhim raqam."""
    v = float(x)
    v = v * (1 + _SILJISH * 1e-9)
    return f"{v:.{n}g}"


def _shart(ok, xabar):
    if not ok:
        raise _Xato(xabar)


def _son(x, nom):
    _shart(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool),
           f"`{nom}` son bo'lishi kerak, sizda esa {type(x).__name__}.")
    _shart(np.isfinite(float(x)), f"`{nom}` NaN yoki cheksiz chiqdi.")
    return float(x)


def _turi(obj, tur, nom):
    _shart(isinstance(obj, tur), f"`{nom}` {tur.__name__} bo'lishi kerak, sizda esa {type(obj).__name__}.")


def _ustunlar(jadval, kerak, nom):
    yoq = [u for u in kerak if u not in jadval.columns]
    _shart(not yoq, f"`{nom}` jadvalida {yoq} ustun(lar)i yo'q. Ustun nomini topshiriqdagidek yozing.")


# ----------------------------------------------------------------------
# har topshiriq uchun kanonik ko'rinish (javobning o'zi emas, undan olingan qisqa satr)
def _k_1_1(n_qator, n_tuman):
    return f"{_r(_son(n_qator, 'n_qator'))}|{_r(_son(n_tuman, 'n_tuman'))}"


def _k_1_2(narx_ortacha, narx_mediana):
    return f"{_r(_son(narx_ortacha, 'narx_ortacha'), 1)}|{_r(_son(narx_mediana, 'narx_mediana'), 1)}"


def _k_2_1(yuqori_chegara, outlier_soni):
    return f"{_r(_son(yuqori_chegara, 'yuqori_chegara'), 2)}|{_r(_son(outlier_soni, 'outlier_soni'))}"


def _k_2_2(toza):
    _turi(toza, pd.DataFrame, 'toza')
    _ustunlar(toza, ['narx', 'maydon'], 'toza')
    return f"{len(toza)}|{_r(toza['narx'].sum())}|{_r(toza['narx'].max())}"


def _k_3_1(r_xom, r_toza):
    return f"{_r(_son(r_xom, 'r_xom'), 3)}|{_r(_son(r_toza, 'r_toza'), 3)}"


def _k_3_2(tuman_narx, eng_qimmat_tuman):
    _turi(tuman_narx, pd.Series, 'tuman_narx')
    _shart(len(tuman_narx) == 6, f"`tuman_narx` da 6 ta tuman bo'lishi kerak, sizda {len(tuman_narx)} ta.")
    _shart(tuman_narx.is_monotonic_decreasing, "`tuman_narx` kattadan kichikka tartiblanmagan: sort_values(ascending=False).")
    juft = ";".join(f"{i}:{_r(v, 1)}" for i, v in tuman_narx.items())
    return f"{juft}|{eng_qimmat_tuman}"


def _k_4_1(toza, eng_qimmat_kv_tuman):
    _turi(toza, pd.DataFrame, 'toza')
    _ustunlar(toza, ['kv_narx'], 'toza')
    return f"{len(toza)}|{_r(toza['kv_narx'].sum())}|{_r(toza['kv_narx'].max())}|{eng_qimmat_kv_tuman}"


def _k_4_2(toza, toifa_soni):
    _turi(toza, pd.DataFrame, 'toza')
    _ustunlar(toza, ['maydon_toifa'], 'toza')
    _turi(toifa_soni, pd.Series, 'toifa_soni')
    nomlar = ['kichik', "o'rta", 'katta', 'juda katta']
    _shart(sorted(map(str, toifa_soni.index)) == sorted(nomlar), f"`toifa_soni` indeksida aynan {nomlar} bo'lsin.")
    vc = toza['maydon_toifa'].astype(str).value_counts()
    return ";".join(f"{n}:{int(toifa_soni[n])}:{int(vc.get(n, 0))}" for n in nomlar)


def _k_5_1(toza, tuman_ohe):
    _turi(toza, pd.DataFrame, 'toza')
    _ustunlar(toza, ['holat_kod'], 'toza')
    _turi(tuman_ohe, pd.DataFrame, 'tuman_ohe')
    yig = sorted(int(v) for v in tuman_ohe.astype(int).sum())
    return f"{_r(toza['holat_kod'].sum())}|{tuman_ohe.shape[0]}x{tuman_ohe.shape[1]}|{yig}"


def _k_5_2(toza):
    _turi(toza, pd.DataFrame, 'toza')
    _ustunlar(toza, ['maydon_mm', 'narx_z'], 'toza')
    mm, z = toza['maydon_mm'], toza['narx_z']
    return (f"{_r(mm.min(), 3)}|{_r(mm.max(), 3)}|{_r(mm.sum(), 2)}|{_r(z.std(), 3)}"
            f"|{_r(z.max(), 2)}|{_r(z.min(), 2)}")


_KANON = {k[3:].replace('_', '.'): f for k, f in list(globals().items()) if k.startswith('_k_')}


def tekshir(vazifa, *obyektlar):
    """Topshiriq natijasini tekshiradi: tekshir('1.1', n_qator, n_tuman)."""
    global _SILJISH
    vazifa = str(vazifa)
    if vazifa not in _KANON:
        print(f"⚠️ '{vazifa}' degan topshiriq yo'q. Mavjudlari: {', '.join(_KANON)}")
        return None
    if any(o is Ellipsis for o in obyektlar):
        print(f"⏳ {vazifa} · Hali bajarilmagan: `...` o'rniga kodingizni yozing.")
        return None
    ball = BALL.get(vazifa, 0)
    kanon = None
    try:
        for siljish in (0, 1, -1):
            _SILJISH = siljish
            k = _KANON[vazifa](*obyektlar)
            if _xesh(vazifa, k) == _JAVOBLAR.get(vazifa):
                kanon = k
                break
    except _Xato as e:
        _holat[vazifa] = False
        print(f"❌ {vazifa} · Natija tuzilishi noto'g'ri: {e}")
        return None
    except Exception as e:
        _holat[vazifa] = False
        print(f"❌ {vazifa} · Tekshirishda xato ({type(e).__name__}: {e}).\n💡 Maslahat: {_MASLAHAT[vazifa]}")
        return None
    finally:
        _SILJISH = 0
    if kanon is not None:
        _holat[vazifa] = True
        print(f"✅ {vazifa} · To'g'ri! (+{ball} ball)")
        if vazifa in _XABAR:
            print("   " + _och(_XABAR[vazifa], vazifa, kanon))
        return None
    _holat[vazifa] = False
    print(f"❌ {vazifa} · Hali to'g'ri emas.\n💡 Maslahat: {_MASLAHAT[vazifa]}")
    return None


def natija():
    """Barcha topshiriqlar bo'yicha joriy natijani chiqaradi."""
    olingan = 0
    print(f"{'Topshiriq':<11}{'Holat':<17}{'Ball':>7}")
    print("-" * 35)
    for v in _KANON:
        h = _holat.get(v)
        b = BALL.get(v, 0) if h else 0
        olingan += b
        belgi = "✅ to'g'ri" if h else ("❌ noto'g'ri" if h is False else "— tekshirilmagan")
        print(f"{v:<11}{belgi:<17}{b:>3} / {BALL.get(v, 0)}")
    print("-" * 35)
    print(f"Avtomatik tekshiruv: {olingan} / {sum(BALL.values())} ball")
    if SAVOL_BALL:
        print(f"✍️ Savollar ({SAVOL_BALL} ball) o'qituvchi tomonidan alohida baholanadi.")
    return None
