import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error

csv_file_path = 'https://storage.googleapis.com/kagglesdsdata/datasets/8085192/12788297/electric_vehicles_dataset.csv?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=gcp-kaggle-com%40kaggle-161607.iam.gserviceaccount.com%2F20250819%2Fauto%2Fstorage%2Fgoog4_request&X-Goog-Date=20250819T193527Z&X-Goog-Expires=259200&X-Goog-SignedHeaders=host&X-Goog-Signature=5fa3f537e66dad969484b453a76f095f1326fc877668c3aecc2c28d71783ce1848be55065fdd54f2c221a5510fe9f37157b7e4aecde2e774972bc6f9d0773ab8ccc97014db26d9d5011eb342cf5e16e634fea4277313cde751c180c526e4e8ce292f23497861a60e98488afd155687d44f4fb9b7cd31e49b8d193f4f391e21108c5d719ff749bc7dd505d38dadf6a3e2a5f0a9d42ecbd60773e256074227ca074d877993b6c482e6b982c6eb9bcc1e1233d6e29d0f0e57c73be7c91b66789aa85c3898d1e2cfb2dd8e993b9e62c3354fcc5e64913b4269be4f8aacfa5a14c3f56d545279202f4d29e836f1777055c0fa550a7addcf280d903b47fd52ec391863'
file = pd.read_csv(csv_file_path, encoding="utf-8", delimiter=',')
try:
    file = pd.read_csv(csv_file_path, encoding="utf-8", delimiter=',')
    print("loaded")
except:
    print("efefefefef")

file.info()

print("missing values")
print(file.isnull().sum())
al = file['Autonomous_Level']
medal = al.median()
al.fillna(medal,inplace=True)
co = file['CO2_Emissions_g_per_km']
medco = co.median()
co.fillna(medco,inplace=True)
file['Safety_Rating'].fillna(file['Safety_Rating'].median(),inplace = True)
features = ['Year', 'Battery_Capacity_kWh', 'Charge_Time_hr', 'Range_km', 'Safety_Rating', 'Units_Sold_2024', 'CO2_Emissions_g_per_km', 'Warranty_Years']
x = file[features].copy()
y = file['Price_USD']

xtrain, xtest, ytrain,ytest = train_test_split(x,y,test_size=0.2,random_state=42)
mod = LinearRegression()
mod.fit(xtrain,ytrain)

ypred = mod.predict(xtest)
mse = mean_squared_error(ytest,ypred)
print("R2 :", r2_score(ytest,ypred))
print("MSE: ", mse)
print("MAE: ",mean_absolute_error(ytest,ypred))


mod = SVR(kernel='rbf', C = 100, epsilon=0.1)
ss = StandardScaler()
ssy = StandardScaler()
xtrain_scale = ss.fit_transform(xtrain)
ytrain_scale = ssy.fit_transform(ytrain.values.reshape(-1, 1)).ravel()
xtest_scale = ss.transform(xtest)
mod.fit(xtrain_scale,ytrain_scale)

ypredscale = mod.predict(xtest_scale)
ypred2 = ssy.inverse_transform(ypredscale.reshape(-1,1)).ravel()
print("R2 :", r2_score(ytest,ypred2))
print("RMSE: ", np.sqrt(mean_squared_error(ytest,ypred2)))
print("MAE: ",mean_absolute_error(ytest,ypred2))

target = 'Price_USD'

# We'll choose a subset of features that are likely to influence price
features = ['Year', 'Battery_Capacity_kWh', 'Range_km', 'Charge_Time_hr', 'Autonomous_Level', 'Safety_Rating', 'Units_Sold_2024', 'Warranty_Years']

# Additionally, incorporate a categorical variable such as Manufacturer using one-hot encoding
df_model = file[features + ['Manufacturer']].copy()
df_model = pd.get_dummies(df_model, columns=['Manufacturer'], drop_first=True)

# Define X and y
X = df_model.drop(target, axis=1, errors='ignore')
y = file[target]

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate the model
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"Linear Regression Model R-squared Score: {r2:.2f}")
print(np.sqrt(mean_squared_error(y_test,y_pred)))
