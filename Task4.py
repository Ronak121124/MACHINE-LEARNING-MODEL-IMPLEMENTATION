# Name: Ronak Manoj Maheshwari
# Topic : A PREDICTIVE MODEL TO CLASSIFY OR PREDICT OUTCOMES FROM A DATASET (E.G., SPAM EMAIL DETECTION).
# Software : Visual Studio Code
# Language : Python

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --- Sample Dataset ---
raw_data = {
    'text': [
        "Hey there, what's up?",
        "URGENT: Your account has been compromised. Click here now!",
        "Meeting at 2pm today, don't be late.",
        "Win a free iPhone now! Limited time offer!",
        "Thanks for the coffee yesterday, it was great.",
        "You have won a lottery of $1,000,000! Claim your prize now.",
        "Can you send me the report by EOD?",
        "Click on this link to get a virus. Just kidding!",
        "Free gift card from Amazon. Claim your prize!",
        "Let's grab lunch on Friday.",
        "Your package is on its way. Track it here.",
        "Your account is in danger. Verify your identity immediately!",
        "Project status update for Q3.",
        "Congratulations! You've been selected for a special prize.",
        "Don't forget to submit your timesheet.",
        "Check out this amazing opportunity to earn money fast.",
        "Reminder: The deadline is tomorrow.",
        "Get rich quick with our new investment plan.",
        "Regarding the new project proposal.",
        "We're having a party this weekend. Hope you can make it!",
        "Your bank account has been locked. Click to unlock.",
        "Hello, how are you doing today?",
        "Amazing discounts on all our products. Shop now!",
        "Here is the finalized budget for the project.",
        "Make money online from the comfort of your home.",
        "Please confirm your attendance for the workshop.",
        "You have a new message from a secret admirer.",
        "Dinner plans for tonight?",
        "Don't miss out on this exclusive offer.",
        "Can we reschedule our call for next week?",
    ],
    'label': [
        'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'spam', 'ham',
        'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'ham',
        'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham'
    ]
}

# --- Data Preparation ---
df = pd.DataFrame(raw_data)
X = df['text']
y = df['label']

vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)

# --- Model Training ---
model = MultinomialNB()
model.fit(X_train, y_train)

# --- Evaluation ---
y_pred = model.predict(X_test)

print("=== Model Evaluation ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}\n")
print("Classification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['ham', 'spam'], yticklabels=['ham', 'spam'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()

# --- Predict New Emails ---
def predict_new_email(text_list):
    text_vectorized = vectorizer.transform(text_list)
    predictions = model.predict(text_vectorized)
    print("\n=== Predictions for New Emails ===")
    for email, prediction in zip(text_list, predictions):
        print(f"Email: '{email}'\nPrediction: {prediction.upper()}\n")

new_emails = [
    "Your account is about to expire, please renew it now.",
    "Hey John, want to get lunch tomorrow?",
    "Congratulations, you have been selected for a free prize!",
    "I'll be at the office around 10am."
]

predict_new_email(new_emails)

# Explaination :

# The confusion matrix shown in the output is a vital tool for evaluating spam classification performance.
# It helps visualize how well the model distinguishes between legitimate (ham) and spam email messages.
# The project begins with a small, hardcoded dataset of 30 labeled emails stored in a DataFrame.
# Each email is labeled as either “ham” or “spam” to train and evaluate the classifier effectively.
# Since machine learning models can’t process raw text, we use CountVectorizer to convert text into numbers.
# This technique tokenizes the text and counts word frequency, creating a sparse matrix of word features.
# Each row in the matrix represents an email, and each column corresponds to a unique word.
# The dataset is split into training and testing sets using Scikit-learn’s train_test_split function.
# This ensures the model is trained on one portion and evaluated on unseen data for generalization.
# We use Multinomial Naive Bayes, a simple and effective algorithm for text classification tasks like spam detection.
# It calculates word probabilities for spam and ham messages and uses them to make predictions.
# After training, the model predicts labels for the test set and compares them to actual labels.
# The confusion matrix summarizes these predictions in a 2x2 grid showing correct and incorrect classifications.
# Top-left shows ham correctly classified as ham; top-right shows ham misclassified as spam.
# Bottom-left shows spam misclassified as ham; bottom-right shows spam correctly classified as spam.
# Seaborn’s heatmap visualizes this matrix with color intensity, making interpretation quick and intuitive.
# The matrix reveals strengths and weaknesses, such as false positives where ham is flagged as spam.
# False positives are critical in real-world use, as they may cause important emails to be missed.
# The script also prints accuracy, classification report, and predictions for new, unseen email samples.
# The classification report includes precision, recall, and F1-score for both spam and ham categories.
# Precision shows how many predicted spam emails were actually spam, while recall shows detection success.
# F1-score balances precision and recall, offering a single metric for overall model performance.
# This project demonstrates a complete machine learning pipeline from data preparation to model evaluation.
# The confusion matrix plays a central role in understanding model behavior and guiding future improvements.
# To improve, we could use a larger dataset, apply stopword removal, or switch to TF-IDF.
# Trying other classifiers like SVM or Random Forest may reduce errors and improve spam detection.
# This foundational project is a great starting point for building scalable, real-world spam filtering systems.

