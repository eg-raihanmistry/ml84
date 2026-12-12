from django.shortcuts import render
from django.conf import settings
import os
import pickle

model_path = os.path.join(settings.BASE_DIR, 'trip_price_predictor_model.pkl')
scaler_path = os.path.join(settings.BASE_DIR, 'scaler.pkl')

with open(model_path, 'rb') as file:
    model = pickle.load(file)

with open(scaler_path, 'rb') as file:
    scaler = pickle.load(file)

def home_func(request):
    predict = None
    if request.method == "POST":
        Trip_Distance_km = request.POST['Trip_Distance_km']
        Trip_Duration_Minutes = request.POST['Trip_Duration_Minutes']
        Time_of_Day = request.POST['Time_of_Day']
        Day_of_Week = request.POST['Day_of_Week']
        Passenger_Count = request.POST['Passenger_Count']
        Traffic_Conditions = request.POST['Traffic_Conditions']
        Weather = request.POST['Weather']
        Base_Fare = request.POST['Base_Fare']
        Per_Km_Rate = request.POST['Per_Km_Rate']
        Per_Minute_Rate = request.POST['Per_Minute_Rate']

        data = [[ Trip_Distance_km, Trip_Duration_Minutes, Time_of_Day, Day_of_Week, Passenger_Count, Traffic_Conditions, Weather, Base_Fare, Per_Km_Rate, Per_Minute_Rate ]]
        scalled_data = scaler.transform(data)
        predict = round(model.predict(scalled_data)[0], 2)

    payload = {
        'predicted_price' : predict
    }

        # print(Trip_Distance_km, Trip_Duration_Minutes, Time_of_Day, Day_of_Week, Passenger_Count, Traffic_Conditions, Weather, Base_Fare, Per_Km_Rate, Per_Minute_Rate)
    return render(request, 'index.html', payload)