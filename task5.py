import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("Program started...")

# Load dataset
df = pd.read_csv("US_Accidents.csv")

print("Dataset loaded")
print("Rows:", df.shape[0])

# Convert time column
df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')

# Extract time features
df['Hour'] = df['Start_Time'].dt.hour
df['Day'] = df['Start_Time'].dt.day_name()

# 1. Accident Severity Distribution
plt.figure(figsize=(8,5))
sns.countplot(x='Severity', data=df)
plt.title("Accident Severity Distribution")
plt.show()

# 2. Accidents by Hour of Day
plt.figure(figsize=(10,5))
sns.countplot(x='Hour', data=df)
plt.title("Accidents by Hour of Day")
plt.show()

# 3. Accidents by Day of Week
plt.figure(figsize=(10,5))
sns.countplot(
    x='Day',
    data=df,
    order=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
)
plt.title("Accidents by Day of Week")
plt.show()

# 4. Top Weather Conditions
top_weather = df['Weather_Condition'].value_counts().head(10)

plt.figure(figsize=(10,5))
sns.barplot(x=top_weather.values, y=top_weather.index)
plt.title("Top 10 Weather Conditions Causing Accidents")
plt.show()

# 5. Road Features Contribution
road_features = ['Amenity','Bump','Crossing','Junction','Traffic_Signal']
road_counts = df[road_features].sum()

plt.figure(figsize=(8,5))
sns.barplot(x=road_counts.index, y=road_counts.values)
plt.title("Road Features Contributing to Accidents")
plt.show()

# 6. Accident Hotspots
plt.figure(figsize=(8,6))
plt.scatter(df['Start_Lng'], df['Start_Lat'], s=1, alpha=0.3)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Accident Hotspots")
plt.show()

print("EDA Completed Successfully")