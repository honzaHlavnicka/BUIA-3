import pandas as pd
csv = pd.read_csv("archive/hotel_booking.csv")
print(csv.head())



# ---------------------------
from sklearn.model_selection import train_test_split

vstupni_atributy = ['is_canceled', 'lead_time',	'arrival_date_year', 'hotel', ]
vystupni_atribut = 'is_canceled'

X_train, X_test, y_train, y_test = train_test_split(csv[vstupni_atributy], csv[vystupni_atribut], test_size=0.3, random_state=4)


print('Velikost trenovaci casti: {}'.format(len(X_train)))
print('Velikost testovaci casti: {}'.format(len(X_test)))

# ---------------------------
