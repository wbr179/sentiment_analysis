import pandas as pd
from sklearn.model_selection import train_test_split

# BoW mit TF-IDF erstellen
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.neighbors import KNeighborsClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.naive_bayes import MultinomialNB

from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FILENAME = "sentiment_analysis.csv"

# CSV einlesen
df = pd.read_csv(FILENAME)

df = df.dropna(subset=["text"])

# X = Features (hier nur Text), y = Label (Sentiment)
X = df["text"]                 # Feature-Spalte: Text
y = df["sentiment"]            # Zielvariable: Sentiment-Label

# Datensatz aufteilen
# teilt Test- und Trainingsdaten zufällig auf --> bias möglich
# Parameter stratify: sorgt dafür, dass von jeder Kategorie gleich viele Daten im Training/Test enthalten sind
train_x, test_x, train_y, test_y = train_test_split(
    X, y,
    stratify=y,          # gleiche Verteilung der Klassen
    test_size=0.25,       # 20% für Test
    random_state=12      # Reproduzierbarkeit
)

# bag of Words mit TF-IDF

vectorizer = TfidfVectorizer()

# Trainingsdaten umwandeln
train_x_bow = vectorizer.fit_transform(train_x)

# Testdaten umwandeln
test_x_bow = vectorizer.transform(test_x)

# KNN Model ------------------------------------------------------------------------

# Modell initialisieren (z. B. mit k=5)
knn_model = KNeighborsClassifier(n_neighbors=5)

# Modell trainieren
knn_model.fit(train_x_bow, train_y)


# Vorhersagen treffen
pred_y_knn = knn_model.predict(test_x_bow)

print("---------------- KNN ---------------")

# Genauigkeit berechnen
accuracy = accuracy_score(test_y, pred_y_knn)
print("Accuracy KNN:", accuracy)

# Klassifikationsreport (Precision, Recall, F1 für jede Klasse)
print("Classification Report:")
print(classification_report(test_y, pred_y_knn))

# Konfusionsmatrix
print("Confusion Matrix:")
print(confusion_matrix(test_y, pred_y_knn))


# Precision: von allen Fällen, die als Intent X klassifiziert wurden, wie viele waren wirklich Intent X?
#       hoch: wenige false positive

# Recall: von allen tatsächlichen Intent X, wie viele hat System ERkannt?
#       hoch: wenige fals negative

# f1 score: kombiniert beides

# support: Anzahl der Vorkommen im Datensatz


print("---------------- Logistic Regression ---------------")

# Modell initialisieren
logreg_model = LogisticRegression(max_iter=1000)  # max_iter erhöhen falls Warnung kommt

# Modell trainieren
logreg_model.fit(train_x_bow, train_y)

# Vorhersagen treffen
pred_y_logreg = logreg_model.predict(test_x_bow)

# Bewertung ausgeben

print("Accuracy Logistic Regression:", accuracy_score(test_y, pred_y_logreg))
print("Classification Report:")
print(classification_report(test_y, pred_y_logreg))


print("------------ decision tree -----------------")

# Modell trainieren
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(train_x_bow, train_y)

pred_y_dt = dt_model.predict(test_x_bow)

print("---------------- Decision Tree ---------------")
print("Accuracy Decision Tree:", accuracy_score(test_y, pred_y_dt))
print("Classification Report:")
print(classification_report(test_y, pred_y_dt))


print("----------------------- naive bayes --------------------")

# Modell initialisieren
nb_model = MultinomialNB()

# Trainieren
nb_model.fit(train_x_bow, train_y)

# Vorhersagen treffen
pred_y_nb = nb_model.predict(test_x_bow)

# Auswertung
print("---------------- Naive Bayes ---------------")
print("Accuracy Naive Bayes:", accuracy_score(test_y, pred_y_nb))
print("Classification Report:")
print(classification_report(test_y, pred_y_nb))


print("------------------- MLP -------------------")

# Neuronales Netz (einfacher MLP)
mlp_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=100, random_state=42)

# Trainieren
mlp_model.fit(train_x_bow, train_y)

# Vorhersagen
pred_y_mlp = mlp_model.predict(test_x_bow)

# Bewertung

print("Accuracy MLP:", accuracy_score(test_y, pred_y_mlp))
print("Classification Report:")
print(classification_report(test_y, pred_y_mlp))


print("------------ Zusammenfassung --------------------")

print("Accuracy KNN:                ", accuracy)
print("Accuracy Logistic Regression:", accuracy_score(test_y, pred_y_logreg))
print("Accuracy Decision Tree:      ", accuracy_score(test_y, pred_y_dt))
print("Accuracy Naive Bayes:        ", accuracy_score(test_y, pred_y_nb))
print("Accuracy MLP:                ", accuracy_score(test_y, pred_y_mlp))