from django.shortcuts import render
from django.template import RequestContext
from django.contrib import messages
from django.http import HttpResponse
from django.conf import settings
import os
import pymysql
from django.core.files.storage import FileSystemStorage
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import io
import base64
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn import svm
import seaborn as sns
from sklearn.metrics import confusion_matrix

global username, X, Y, dataset
global uname, rf_model, scaler, label_encoder
global X_train, X_test, y_train, y_test, labels
global accuracy, precision, recall, fscore

rf_model = None
scaler = None
label_encoder = []
labels = []

X = None
Y = None
dataset = None

X_train = None
X_test = None
y_train = None
y_test = None

accuracy = []
precision = []
recall = []
fscore = []

CATEGORICAL_COLS = ["Gender", "Physical_Activity", "Sleep_Quality", "Mood"]
NUMERIC_COLS = ["Heart_Rate"]
FEATURE_COLS = ["Gender", "Heart_Rate", "Physical_Activity", "Sleep_Quality", "Mood"]


def PredictParam(request):
    if request.method == 'GET':
        return render(request, 'PredictParam.html', {})


def PredictFile(request):
    if request.method == 'GET':
        if rf_model is None or scaler is None or len(label_encoder) == 0:
            return render(request, 'UserScreen.html', {'data': 'Please Train Model First (Admin Side)'})
        return render(request, 'PredictFile.html', {})


def PredictParamAction(request):
    global username
    global rf_model, scaler, label_encoder, labels
    if request.method == 'POST':
        if rf_model is None or scaler is None or len(label_encoder) == 0:
            return render(request, 'UserScreen.html', {'data': 'Please Train Model First (Admin Side)'})

        gender = request.POST.get('t1', False)
        heart = request.POST.get('t2', False)
        activity = request.POST.get('t3', False)
        sleep = request.POST.get('t4', False)
        mood = request.POST.get('t5', False)

        testData = pd.DataFrame(
            [[gender.strip(), float(heart.strip()), activity.strip(), sleep.strip(), mood.strip()]],
            columns=FEATURE_COLS
        )
        temp = testData.values.copy()

        for col, le in label_encoder:
            testData[col] = le.transform(testData[col].astype(str))

        testData["Heart_Rate"] = pd.to_numeric(testData["Heart_Rate"], errors="coerce")
        testData.fillna(0, inplace=True)
        testData = scaler.transform(testData.values)
        predict = rf_model.predict(testData)

        columns = FEATURE_COLS
        output = '<table border=1 align=center width=100%><tr>'
        for c in columns:
            output += '<th><font size=3 color=black>' + c + '</font></th>'
        output += '<th><font size=3 color=black>Predicted Health Status</font></th></tr>'
        for i in range(len(temp)):
            output += '<tr>'
            for j in range(len(temp[i])):
                output += '<td><font size=3 color=black>' + str(temp[i, j]) + '</font></td>'
            status = labels[predict[i]]
            if status == 'Low':
                output += '<td><font size=3 color=green>Good Health Predicted</font></td>'
            elif status == 'Moderate':
                output += '<td><font size=3 color=orange>Moderate Health Predicted</font></td>'
            else:
                output += '<td><font size=3 color=red>Low Health Predicted</font></td>'
            output += '</tr>'
        output += '</table><br/><br/><br/><br/>'

        prob = rf_model.predict_proba(testData).ravel()
        bars = labels
        y_pos = np.arange(len(bars))
        plt.figure(figsize=(4, 3))
        plt.bar(y_pos, prob)
        plt.xticks(y_pos, bars)
        plt.xlabel("Health Status")
        plt.ylabel("Probability")
        plt.title("Health Predicted Probability Graph")
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.clf()
        plt.cla()

        return render(request, 'UserScreen.html', {'data': output, 'img': img_b64})


def PredictFileAction(request):
    global rf_model, scaler, label_encoder, labels
    if request.method == 'POST':
        if rf_model is None or scaler is None or len(label_encoder) == 0:
            return render(request, 'UserScreen.html', {'data': 'Please Train Model First (Admin Side)'})

        myfile = request.FILES['t1'].read()
        fname = request.FILES['t1'].name
        path = "HealthApp/static/" + fname
        if os.path.exists(path):
            os.remove(path)
        with open(path, "wb") as file:
            file.write(myfile)

        testData = pd.read_csv(path)
        testData = testData[FEATURE_COLS]
        temp = testData.values.copy()

        for col, le in label_encoder:
            testData[col] = le.transform(testData[col].astype(str))

        testData["Heart_Rate"] = pd.to_numeric(testData["Heart_Rate"], errors="coerce")
        testData.fillna(0, inplace=True)
        testData = scaler.transform(testData.values)
        predict = rf_model.predict(testData)

        columns = FEATURE_COLS
        output = '<table border=1 align=center width=100%><tr>'
        for c in columns:
            output += '<th><font size=3 color=black>' + c + '</font></th>'
        output += '<th><font size=3 color=black>Predicted Health Status</font></th></tr>'
        for i in range(len(temp)):
            output += '<tr>'
            for j in range(len(temp[i])):
                output += '<td><font size=3 color=black>' + str(temp[i][j]) + '</font></td>'
            status = labels[predict[i]]
            if status == 'Low':
                output += '<td><font size=3 color=green>Good Health Predicted</font></td>'
            elif status == 'Moderate':
                output += '<td><font size=3 color=orange>Moderate Health Predicted</font></td>'
            else:
                output += '<td><font size=3 color=red>Low Health Predicted</font></td>'
            output += '</tr>'
        output += '</table><br/><br/><br/><br/>'

        return render(request, 'UserScreen.html', {'data': output})


def LoadDatasetAction(request):
    if request.method == 'POST':
        global dataset, labels
        myfile = request.FILES['t1'].read()
        fname = request.FILES['t1'].name
        path = "HealthApp/static/" + fname
        if os.path.exists(path):
            os.remove(path)
        with open(path, "wb") as file:
            file.write(myfile)

        dataset = pd.read_csv(path)
        dataset = dataset[FEATURE_COLS + ["Health_Risk_Level"]]
        columns = dataset.columns
        labels = np.unique(dataset['Health_Risk_Level']).ravel()
        data = dataset.values

        output = '<table border=1 align=center width=100%><tr>'
        for c in columns:
            output += '<th><font size=3 color=black>' + c + '</font></th>'
        output += '</tr>'
        for i in range(len(data)):
            output += '<tr>'
            for j in range(len(data[i])):
                output += '<td><font size=3 color=black>' + str(data[i, j]) + '</font></td>'
            output += '</tr>'
        output += '</table><br/><br/><br/><br/>'

        return render(request, 'AdminScreen.html', {'data': output})


def calculateMetrics(algorithm, y_test, predict):
    global accuracy, precision, recall, fscore
    a = accuracy_score(y_test, predict) * 100
    p = precision_score(y_test, predict, average='macro') * 100
    r = recall_score(y_test, predict, average='macro') * 100
    f = f1_score(y_test, predict, average='macro') * 100
    accuracy.append(round(a, 3))
    precision.append(round(p, 3))
    recall.append(round(r, 3))
    fscore.append(round(f, 3))


def trainAlgorithms(X_train, X_test, y_train, y_test):
    global rf_model, labels
    rf_model = RandomForestClassifier()
    rf_model.fit(X_train, y_train)
    predict = rf_model.predict(X_test)
    calculateMetrics("Random Forest", y_test, predict)
    conf_matrix = confusion_matrix(y_test, predict, labels=np.unique(y_test))

    svm_cls = svm.SVC()
    svm_cls.fit(X_train, y_train)
    predict = svm_cls.predict(X_test)
    calculateMetrics("SVM", y_test, predict)

    dt_cls = DecisionTreeClassifier()
    dt_cls.fit(X_train, y_train)
    predict = dt_cls.predict(X_test)
    calculateMetrics("Decision Tree", y_test, predict)

    algorithms = ['Random Forest', 'SVM', 'Decision Tree']
    output = '<table border=1 align=center width=100%>'
    output += '<tr><th>Algorithm Name</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>FSCORE</th></tr>'
    for i in range(len(algorithms)):
        output += '<tr><td>' + algorithms[i] + '</td><td>' + str(accuracy[i]) + '</td><td>' + str(precision[i]) + '</td><td>' + str(recall[i]) + '</td><td>' + str(fscore[i]) + '</td></tr>'
    output += '</table><br/><br/>'

    df = pd.DataFrame([
        ['Random Forest', 'Accuracy', accuracy[0]], ['Random Forest', 'Precision', precision[0]], ['Random Forest', 'Recall', recall[0]], ['Random Forest', 'FSCORE', fscore[0]],
        ['SVM', 'Accuracy', accuracy[1]], ['SVM', 'Precision', precision[1]], ['SVM', 'Recall', recall[1]], ['SVM', 'FSCORE', fscore[1]],
        ['Decision Tree', 'Accuracy', accuracy[2]], ['Decision Tree', 'Precision', precision[2]], ['Decision Tree', 'Recall', recall[2]], ['Decision Tree', 'FSCORE', fscore[2]],
    ], columns=['Parameters', 'Algorithms', 'Value'])

    figure, axis = plt.subplots(nrows=1, ncols=2, figsize=(10, 3))
    axis[0].set_title("Confusion Matrix Prediction Graph")
    axis[1].set_title("All Algorithms Performance Graph")
    ax = sns.heatmap(conf_matrix, xticklabels=labels, yticklabels=labels, annot=True, cmap="viridis", fmt="g", ax=axis[0])
    ax.set_ylim([0, len(labels)])
    df.pivot(index="Parameters", columns="Algorithms", values="Value").plot(ax=axis[1], kind='bar')
    plt.title("All Algorithms Performance Graph")
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    plt.clf()
    plt.cla()
    return output, img_b64


def TrainML(request):
    if request.method == 'GET':
        global dataset, rf_model, scaler, label_encoder, X, Y
        global X_train, X_test, y_train, y_test, labels
        global accuracy, precision, recall, fscore

        if dataset is None:
            return render(request, 'AdminScreen.html', {'data': 'Please load the dataset first.'})

        accuracy = []
        precision = []
        recall = []
        fscore = []
        label_encoder = []

        # Work on a fresh copy so re-training doesn't see already-encoded data
        data = dataset.copy()

        # Explicitly encode known categorical columns (don't rely on dtype detection)
        for col in CATEGORICAL_COLS:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            label_encoder.append((col, le))

        # Force numeric columns to be numeric
        for col in NUMERIC_COLS:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        # Encode the target
        target_le = LabelEncoder()
        data['Health_Risk_Level'] = target_le.fit_transform(data['Health_Risk_Level'].astype(str))
        labels = target_le.classes_

        data.fillna(0, inplace=True)

        Y = data['Health_Risk_Level'].values
        X = data.drop(['Health_Risk_Level'], axis=1).values

        indices = np.arange(X.shape[0])
        np.random.shuffle(indices)
        X = X[indices]
        Y = Y[indices]

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

        output, img_b64 = trainAlgorithms(X_train, X_test, y_train, y_test)
        return render(request, 'AdminScreen.html', {'data': output, 'img': img_b64})


def LoadDataset(request):
    if request.method == 'GET':
        return render(request, 'LoadDataset.html', {})


def AdminLoginAction(request):
    global username
    if request.method == 'POST':
        username = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        if username == 'admin' and password == 'admin':
            return render(request, "AdminScreen.html", {'data': 'Welcome ' + username})
        return render(request, 'AdminLogin.html', {'data': 'Invalid username'})


def RegisterAction(request):
    if request.method == 'POST':
        global username
        username = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        contact = request.POST.get('t3', False)
        email = request.POST.get('t4', False)
        address = request.POST.get('t5', False)

        output = "none"
        con = pymysql.connect(host='127.0.0.1', port=3306, user='root', password='Supriya@5082', database='studenthealth', charset='utf8')
        with con:
            cur = con.cursor()
            cur.execute("select username FROM register")
            rows = cur.fetchall()
            for row in rows:
                if row[0] == username:
                    output = username + " Username already exists"
                    break
        if output == "none":
            db_connection = pymysql.connect(host='127.0.0.1', port=3306, user='root', password='Supriya@5082', database='studenthealth', charset='utf8')
            db_cursor = db_connection.cursor()
            student_sql_query = "INSERT INTO register VALUES('" + username + "','" + password + "','" + contact + "','" + email + "','" + address + "')"
            db_cursor.execute(student_sql_query)
            db_connection.commit()
            if db_cursor.rowcount == 1:
                output = "Signup process completed. Login to perform Health Monitoring activities"
        return render(request, 'Register.html', {'data': output})


def UserLoginAction(request):
    global username
    if request.method == 'POST':
        status = "none"
        users = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        con = pymysql.connect(host='127.0.0.1', port=3306, user='root', password='Supriya@5082', database='studenthealth', charset='utf8')
        with con:
            cur = con.cursor()
            cur.execute("select username,password FROM register")
            rows = cur.fetchall()
            for row in rows:
                if row[0] == users and row[1] == password:
                    username = users
                    status = "success"
                    break
        if status == 'success':
            return render(request, "UserScreen.html", {'data': 'Welcome ' + username})
        return render(request, 'UserLogin.html', {'data': 'Invalid username'})


def Register(request):
    if request.method == 'GET':
        return render(request, 'Register.html', {})


def UserLogin(request):
    if request.method == 'GET':
        return render(request, 'UserLogin.html', {})


def AdminLogin(request):
    if request.method == 'GET':
        return render(request, 'AdminLogin.html', {})


def index(request):
    if request.method == 'GET':
        return render(request, 'index.html', {})
