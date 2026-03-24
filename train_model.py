import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
data = pd.read_csv("spam.csv",encoding='latin-1')
data = data[['v1','v2']]
data.columns=['label','message']

vectorizer = TfidfVectorizer(stop_words = 'english')
X = vectorizer.fit_transform(data['message'])

y = data['label'].map({'ham':0,'spam':1})

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2 , random_state=42)

model = MultinomialNB()
model.fit(X_train,y_train)

y_pred = model.predict(X_test)

# Training accuracy
train_pred = model.predict(X_train)
print("Training Accuracy:", accuracy_score(y_train, train_pred))

# Testing accuracy
test_pred = model.predict(X_test)
print("Testing Accuracy:", accuracy_score(y_test, test_pred))
def predict_message(msg):
    msg_vec = vectorizer.transform([msg])
    result = model.predict(msg_vec)[0]
    prob = model.predict_proba(msg_vec)[0][1]

    if result == 1:
        print(f"🚨 SCAM (Probability: {prob:.2f})")
    else:
        print(f"✅ SAFE (Probability: {1 - prob:.2f})")


pickle.dump(model,open("model.pkl","wb"))
pickle.dump(vectorizer,open("vectorizer.pkl","wb"))
predict_message("You have won a free ticket. Call now")
predict_message("Free entry in a weekly competition, win cash prize")
predict_message("Free entry in competition")
predict_message("Win cash prize now")
predict_message("Hey let's meet tomorrow")
predict_message("Send OTP to verify account")