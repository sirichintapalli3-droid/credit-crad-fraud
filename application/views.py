from django.shortcuts import render,redirect
from django.contrib.auth.models import User
from django.contrib import messages
from django.contrib.auth import login ,logout,authenticate
from django.core.files.storage import default_storage
import matplotlib.pyplot as plt
import pandas as pd
import os
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Dropout, Flatten, BatchNormalization
from xgboost import XGBClassifier
import joblib
from tensorflow.keras.layers import GRU
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Dropout, Flatten, Dense, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Conv1D, Add, BatchNormalization, Activation, MaxPooling1D, Flatten, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

# Required for plotting
import matplotlib.pyplot as plt
import seaborn as sns

# Declare label list (used in your classification report & confusion matrix)
Label = ["No Fraud", "Fraud"]

# Global variables for dataset and model training
x_train = None
x_test = None
y_train = None
y_test = None
df = None
x = None
y = None
le = None
accuracy = []
precision = []
recall = []
fscore = []

# Create your views here.
def home(request):
    return render(request,'Home.html')

from django.shortcuts import render

def about(request):
    return render(request, 'about.html')

def register(request):
    if request.method == 'POST':
        First_Name = request.POST['name']
        Email = request.POST['email']
        username = request.POST['username']
        password = request.POST['password']
        confirmation_password = request.POST['cnfm_password']
        select_user=request.POST['role']
        if select_user=='admin':
            admin=True
        else:
            admin=False
        if password == confirmation_password:
            if User.objects.filter(username=username).exists():
                messages.error(request, 'Username already exists, please choose a different one.')
                return redirect('register')
            else:
                if User.objects.filter(email=Email).exists():
                    messages.error(request, 'Email already exists, please choose a different one.')
                    return redirect('register')
                else:
                    user = User.objects.create_user(
                        username=username,
                        password=password,
                        email=Email,
                        first_name=First_Name,
                        is_staff=admin
                    )
                    user.save()
                    return redirect('login')
        else:
            messages.error(request, 'Passwords do not match.')
        return render(request, 'register.html')
    return render(request, 'register.html')
def login_view(request):
    if request.method == "POST":
        username = request.POST.get('username')
        password = request.POST.get('password')
        if User.objects.filter(username=username).exists():
            user=User.objects.get(username=username)
            if user.check_password(password):
                user = authenticate(username=username,password=password)
                if user is not None:
                    login(request,user)
                    messages.success(request,'login successfull')
                    return redirect('/')
                else:
                   messages.error(request,'please check the Password Properly')
                   return redirect('login')
            else:
                messages.error(request,"please check the Password Properly")  
                return redirect('login') 
        else:
            messages.error(request,"username doesn't exist")
            return redirect('login')
    return render(request,'login.html')
def logout_view(request):
    logout(request)
    return redirect('login')

import os

# Ensure 'static/images' directory exists
os.makedirs(os.path.join('static', 'images'), exist_ok=True)
chart_path = os.path.join('static', 'images', 'performance_chart.png')


from django.shortcuts import render
from django.core.files.storage import default_storage
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model

# Global variables
X = y = df = None
le = LabelEncoder()
labels = ["No Fraud", "Fraud"]  # Based on earlier context

# ----------------- UPLOAD FUNCTION -----------------
def Upload_data(request):
    load = True
    global df, x, y

    if request.method == 'POST' and request.FILES.get('file'):
        uploaded_file = request.FILES['file']
        file_path = default_storage.save(uploaded_file.name, uploaded_file)

        # Read uploaded file
        df = pd.read_csv(default_storage.path(file_path), low_memory=False)
        df.drop(["first", "last","gender","dob",'merchant'], axis=1, inplace=True)


        # Drop unwanted columns
        

        # Delete file after reading
        default_storage.delete(file_path)

        # Preview uploaded data
        outdata = df.head(100)

        return render(request, 'prediction.html', {'predict': outdata.to_html(classes='table table-striped')})

    return render(request, 'prediction.html', {'upload': load})

# ----------------- PREPROCESS FUNCTION -----------------
# ----------------- PREPROCESS FUNCTION -----------------
def preprocess(request):
    global df, x, y, le,x_train,x_test,y_train,y_test

    # Label encode categorical columns
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'bool':
            df[col] = le.fit_transform(df[col].astype(str))

    # Save processed DataFrame
    df_encoded =df.copy()
    df_encoded['is_fraud'] = y

    # Save to CSV
    df_encoded.to_csv('credit_card_fraud_encoded.csv', index=False)

    # Preview first 10 rows
    preview_df = df_encoded.head(10)
    x= df.drop('is_fraud', axis=1)
    y = df['is_fraud']
    from sklearn.model_selection import train_test_split
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,random_state=42)

    return render(request, 'prediction.html', {
        'message': '✅ Preprocessing completed and credit_card_fraud_encoded.csv saved.',
        'preview': preview_df.to_html(classes='table table-bordered table-sm')
    })



from django.shortcuts import render
import numpy as np
import pandas as pd
import random
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, classification_report






def performance_metrics(algorithm, predict, testY):
    # Calculate performance metrics
    testY = testY.astype('int64')
    predict = predict.astype('int64')
    p = precision_score(testY, predict, average='macro') * 100
    r = recall_score(testY, predict, average='macro') * 100
    f = f1_score(testY, predict, average='macro') * 100
    a = accuracy_score(testY, predict) * 100
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    # Print metrics to console
    print(f'{algorithm} Accuracy    : {a}')
    print(f'{algorithm} Precision   : {p}')
    print(f'{algorithm} Recall      : {r}')
    print(f'{algorithm} FSCORE      : {f}')

    # Classification report
    report = classification_report(testY, predict, target_names=Label)
    print(f'\n{algorithm} classification report\n{report}')

    # Confusion matrix (stored but not displayed in web context)
    conf_matrix = confusion_matrix(testY, predict)
    print(f'\n{algorithm} Confusion Matrix:\n{conf_matrix}')
        
        
def train_random_forest_view(request):
    import os
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    global x_train, x_test, y_train, y_test

    # Ensure the model directory exists
    os.makedirs('model', exist_ok=True)

    model_path = 'model/RandomForestClassifier.pkl'

    if os.path.exists(model_path):
        try:
            rf = joblib.load(model_path)
            print("✅ RandomForestClassifier model loaded successfully.")
        except Exception as e:
            print(f"❌ Failed loading RandomForest model ({e}). Retraining...")
            if 'x_train' not in globals() or x_train is None:
                return render(request, 'prediction.html', {'error': 'Dataset not processed. Run preprocessing before training.'})
            rf = RandomForestClassifier()
            rf.fit(x_train, y_train)
            joblib.dump(rf, model_path, protocol=4)
            print("✅ RandomForestClassifier retrained and saved.")
    else:
        print("❌ Model not found. Training RandomForestClassifier...")
        rf = RandomForestClassifier()
        rf.fit(x_train, y_train)
        joblib.dump(rf, model_path, protocol=4)
        print("✅ RandomForestClassifier model trained and saved.")

    # Prediction
    y_pred = rf.predict(x_test)

    # Evaluation using shared metrics function
    performance_metrics("RandomForestClassifier", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'RandomForestClassifier',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })

model1 = None
model2 = None

def get_models():
    global model1, model2

    if model1 is None:
        model1 = load_model("models/model1.h5", compile=False)
        print("✅ Model 1 loaded once")

    if model2 is None:
        model2 = load_model("models/model2.h5", compile=False)
        print("✅ Model 2 loaded once")

    return model1, model2

def train_ensemble_view(request):
    import numpy as np
    from django.shortcuts import render

    global x_test, y_test

    model1, model2 = get_models()  # ⚡ instant after first call

    pred1 = model1.predict(x_test, verbose=0)
    pred2 = model2.predict(x_test, verbose=0)

    ensemble_pred = (pred1 + pred2) / 2
    ensemble_labels = np.argmax(ensemble_pred, axis=1)

    performance_metrics("Ensemble Model", ensemble_labels, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'Ensemble Model',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })


def train_decision_tree_view(request):
    from sklearn.tree import DecisionTreeClassifier

    global x_train, x_test, y_train, y_test
    model_path = 'model/DecisionTreeClassifier.pkl'
    os.makedirs('model', exist_ok=True)

    if os.path.exists(model_path):
        try:
            dt = joblib.load(model_path)
            print("✅ DecisionTreeClassifier model loaded successfully.")
        except Exception as e:
            print(f"❌ Failed loading DecisionTree model ({e}). Retraining...")
            if 'x_train' not in globals() or x_train is None:
                return render(request, 'prediction.html', {'error': 'Dataset not processed. Run preprocessing before training.'})
            dt = DecisionTreeClassifier()
            dt.fit(x_train, y_train)
            joblib.dump(dt, model_path, protocol=4)
            print("✅ DecisionTreeClassifier retrained and saved.")
    else:
        print("❌ DecisionTreeClassifier model not found. Training...")
        dt = DecisionTreeClassifier()
        dt.fit(x_train, y_train)
        joblib.dump(dt, model_path, protocol=4)
        print("✅ DecisionTreeClassifier model trained and saved.")

    # Prediction and evaluation
    y_pred = dt.predict(x_test)
    performance_metrics("DecisionTreeClassifier", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'DecisionTreeClassifier',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })

def train_stacked_model_view(request):
    # Load your dataset here
    # Replace this with your actual data loading logic
    #from your_module import X_selected, y_selected  # Optional: if using a shared module
    import os
    import joblib
    from sklearn.ensemble import RandomForestClassifier, StackingClassifier
    from sklearn.svm import SVC
    from xgboost import XGBClassifier
    from sklearn.linear_model import LogisticRegression

    global x_train, x_test, y_train, y_test

    if x_train is None or y_train is None or x_test is None or y_test is None:
        return render(request, 'prediction.html', {'error': '❌ Dataset not found or not processed yet.'})

    model_path = 'model/Stacked_RF_XGB_SVM.pkl'
    os.makedirs('model', exist_ok=True)

    try:
        if os.path.exists(model_path):
            stack_model = joblib.load(model_path)
            print("✅ Stacked model (RF + XGB + SVM) loaded successfully.")
        else:
            raise FileNotFoundError("Model file not found.")
    except Exception as e:
        print(f"❌ Loading failed due to: {e}. Retraining the stacked model...")

        # Base learners (reduced complexity for memory efficiency)
        rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=1)
        xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=1)
        svm = SVC(probability=True, kernel='rbf', random_state=42)

        # Meta-learner
        meta_model = LogisticRegression()

        # Stacking model (single-threaded with fewer CV folds to reduce memory usage)
        stack_model = StackingClassifier(
            estimators=[
                ('rf', rf),
                ('xgb', xgb),
                ('svm', svm)
            ],
            final_estimator=meta_model,
            cv=3,
            passthrough=False,
            n_jobs=1
        )

        # Train
        stack_model.fit(x_train, y_train)

        # Save with protocol 4 for Python 3.7 compatibility
        joblib.dump(stack_model, model_path, protocol=4)
        print("✅ Stacked model trained and saved.")

    # Prediction
    y_pred = stack_model.predict(x_test)

    # Evaluation
    performance_metrics("Stacked_RF_XGB_SVM", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'Stacked_RF_XGB_SVM',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })

import os
import pandas as pd
import matplotlib.pyplot as plt
from django.shortcuts import render

def performance_summary_view(request):
    global accuracy, precision, recall, fscore

    algorithm_names = ["Random Forest", "Decision Tree", "Stacked model"]

    if len(accuracy) < len(algorithm_names):
        return render(request, 'prediction.html', {'error': '❌ Not all models have been evaluated yet.'})

    columns = ["Algorithm Name", "Precision", "Recall", "F1 Score", "Accuracy"]
    values = []

    for i in range(len(algorithm_names)):
        values.append([
            algorithm_names[i],
            round(precision[i], 2),
            round(recall[i], 2),
            round(fscore[i], 2),
            round(accuracy[i], 2)
        ])

    temp = pd.DataFrame(values, columns=columns)

    # Save performance chart to static/images/
    static_images_dir = os.path.join('static', 'images')
    os.makedirs(static_images_dir, exist_ok=True)  # Ensure directory exists

    chart_path = os.path.join(static_images_dir, 'performance_chart_new.png')

    # Plot the chart
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle("Performance Metrics of Different Models", fontsize=16)

    axs[0, 0].bar(temp["Algorithm Name"], temp["Precision"], color='skyblue')
    axs[0, 0].set_title("Precision")
    axs[0, 0].tick_params(axis='x', rotation=15)

    axs[0, 1].bar(temp["Algorithm Name"], temp["Recall"], color='orange')
    axs[0, 1].set_title("Recall")
    axs[0, 1].tick_params(axis='x', rotation=15)

    axs[1, 0].bar(temp["Algorithm Name"], temp["F1 Score"], color='green')
    axs[1, 0].set_title("F1 Score")
    axs[1, 0].tick_params(axis='x', rotation=15)

    axs[1, 1].bar(temp["Algorithm Name"], temp["Accuracy"], color='purple')
    axs[1, 1].set_title("Accuracy")
    axs[1, 1].tick_params(axis='x', rotation=15)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(chart_path)
    plt.close()

    return render(request, 'prediction.html', {
        'table': temp.to_html(classes='table table-bordered table-hover', index=False),
        'chart_url': '/static/images/performance_chart_new.png'
    })

def predict_view(request):
    if request.method == 'POST' and request.FILES.get('file'):
        import pandas as pd
        import numpy as np
        import joblib
        from django.core.files.storage import default_storage

        labels = ['No Fraud', 'Fraud']

        # Read uploaded CSV file
        uploaded_file = request.FILES['file']
        file_path = default_storage.save(uploaded_file.name, uploaded_file)
        test = pd.read_csv(default_storage.path(file_path))
        default_storage.delete(file_path)

        # Ensure 16 features
        if test.shape[1] < 17:
            for i in range(17 - test.shape[1]):
                test[f'dummy_{i}'] = 0
        elif test.shape[1] > 17:
            test = test.iloc[:, :17]

        # Convert to array (2D)
        test_array = test.values

        # Load stacked model
        try:
            model = joblib.load('model/Stacked_RF_XGB_SVM.pkl')
        except Exception as e:
            print(f"❌ Failed loading stacked model: {e}")
            return render(request, 'prediction.html', {'error': 'Model load failed. Re-train the stacked model from the UI (Stacked model) or ensure models were created with this Python version.'})

        # Predict
        predictions = model.predict(test_array)

        # Map predictions to labels
        test['Predicted_Label'] = [labels[int(p)] for p in predictions]

        return render(request, 'prediction.html', {
            'predict': test.head(100).to_html(classes='table table-bordered', index=False)
        })

    return render(request, 'prediction.html', {'test': True})

