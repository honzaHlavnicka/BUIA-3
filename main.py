import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

csv = pd.read_csv("archive/hotel_booking.csv")
print(csv.head())

# ---------------------------
MESICE = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


def vytvor_odvozene_priznaky(df: pd.DataFrame) -> pd.DataFrame:
    """Vypočítá odvozené příznaky přímo uvnitř pipeline bez úpravy původních dat."""
    vystup = df.copy()
    children = vystup["children"].fillna(0)
    vystup["pocet_lidi"] = vystup["adults"] + children + vystup["babies"]
    # V datech jsou řádky s počtem lidí 0 -> nahradíme 0 jedničkou, aby nedošlo k dělení nulou
    vystup["cena_za_osobu"] = vystup["adr"] / vystup["pocet_lidi"].replace(0, 1)

    vystup["celkem_noci"] = vystup["stays_in_weekend_nights"] + vystup["stays_in_week_nights"]
    vystup["pomer_vikendu"] = vystup["stays_in_weekend_nights"] / vystup["celkem_noci"].replace(0, 1)

    mesic_cislo = vystup["arrival_date_month"].map(MESICE)
    vystup["mesic_sin"] = np.sin(2 * np.pi * mesic_cislo / 12)
    vystup["mesic_cos"] = np.cos(2 * np.pi * mesic_cislo / 12)

    vystup["cestovka"] = vystup["agent"].apply(
        lambda x: "bez_cestovky" if pd.isna(x) else str(int(x))
    )
    return vystup


surove_vstupni_atributy = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "agent",
    "hotel",
    "deposit_type",
    "market_segment",
    "customer_type",
    "country",
    "meal",
    "distribution_channel",
    "reserved_room_type",
]

ciselne_atributy = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "mesic_sin",
    "mesic_cos",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "celkem_noci",
    "pomer_vikendu",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "pocet_lidi",
    "cena_za_osobu",
]
kategoricke_atributy = [
    "cestovka",
    "hotel",
    "deposit_type",
    "market_segment",
    "customer_type",
    "country",
    "meal",
    "distribution_channel",
    "reserved_room_type",
]

X = csv[surove_vstupni_atributy]
y = csv["is_canceled"]

# Náhodné rozdělení zamíchaných dat: 90 % trénovací, 10 % testovací
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.1,
    shuffle=True,
    random_state=42,
)

print(f"Velikost trenovaci casti: {len(X_train)}")
print(f"Velikost testovaci casti: {len(X_test)}")

# ---------------------------
# Zpracování vstupů uvnitř pipeline: doplnění chybějících hodnot a one-hot encoding kategorií
kategoricka_vetev = Pipeline(
    steps=[
        ("doplneni", SimpleImputer(strategy="constant", fill_value="neznama")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

preprocesor = ColumnTransformer(
    transformers=[
        ("ciselne", SimpleImputer(strategy="constant", fill_value=0), ciselne_atributy),
        ("kategorie", kategoricka_vetev, kategoricke_atributy),
    ]
)

# Klasifikační náhodný les (Random Forest Classifier)
les = RandomForestClassifier(
    n_estimators=100,         # počet stromů v lese
    criterion="gini",         # kritérium čistoty rozdělení ("gini" nebo "entropy")
    max_depth=None,           # maximální hloubka stromu (None = bez omezení)
    min_samples_split=2,      # minimální počet vzorků pro rozdělení uzlu
    min_samples_leaf=1,       # minimální počet vzorků v listu
    max_features="sqrt",      # počet atributů zvažovaných při každém dělení (odmocnina z počtu)
    bootstrap=True,           # použití bootstrap vzorkování pro jednotlivé stromy
    random_state=42,          # seed pro reprodukovatelnost výsledků
    n_jobs=-1,                # využití všech dostupných jader CPU
)

model = Pipeline(
    steps=[
        ("odvozene_priznaky", FunctionTransformer(vytvor_odvozene_priznaky, validate=False)),
        ("preprocesor", preprocesor),
        ("les", les),
    ]
)

model.fit(X_train, y_train)

# Predikce a vyhodnocení na trénovacích i testovacích datech
y_train_pred = model.predict(X_train)
y_pred = model.predict(X_test)
train_acc = accuracy_score(y_train, y_train_pred)
acc = accuracy_score(y_test, y_pred)

ukazka_po_upravach = model.named_steps["odvozene_priznaky"].transform(X_test.iloc[:1])
pocet_sloupcu = model.named_steps["preprocesor"].transform(ukazka_po_upravach).shape[1]
print(f"Celkovy pocet vstupnich sloupcu po zakodovani: {pocet_sloupcu}")
print(f"Train accuracy: {train_acc:.4f}")
print(f"Test accuracy (presnost): {acc:.4f}")
print("Matice zamen (confusion matrix):")
print(confusion_matrix(y_test, y_pred))
print("Klasifikacni report:")
print(classification_report(y_test, y_pred, digits=4))

# Výpis důležitosti sloupců z modelu (Gini importance / součet = 1.0)
nazvy_sloupcu = model.named_steps["preprocesor"].get_feature_names_out()
dulezitosti = model.named_steps["les"].feature_importances_

prehled_dulezitosti = pd.DataFrame({
    "sloupec": nazvy_sloupcu,
    "dulezitost": dulezitosti,
})


def zjisti_puvodni_atribut(nazev: str) -> str:
    if nazev.startswith("ciselne__"):
        return nazev.removeprefix("ciselne__")
    bez_prefixu = nazev.removeprefix("kategorie__")
    for kat in sorted(kategoricke_atributy, key=len, reverse=True):
        if bez_prefixu.startswith(f"{kat}_"):
            return kat
    return bez_prefixu


# Agregace one-hot sloupců zpět pod původní název atributu
prehled_dulezitosti["atribut"] = prehled_dulezitosti["sloupec"].apply(zjisti_puvodni_atribut)
agregovane = (
    prehled_dulezitosti.groupby("atribut")["dulezitost"]
    .sum()
    .sort_values(ascending=False)
)

print("\nDulezitost atributu pro model (soucet = 100 %):")
for atribut, hodnota in agregovane.items():
    print(f"  {atribut:32s}: {hodnota * 100:5.2f} %")

print("\nTop 15 nejdulezitejsich konkretnich sloupcu:")
for _, radek in prehled_dulezitosti.sort_values("dulezitost", ascending=False).head(15).iterrows():
    print(f"  {radek['sloupec']:40s}: {radek['dulezitost'] * 100:5.2f} %")
# ---------------------------
