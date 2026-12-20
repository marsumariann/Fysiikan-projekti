import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st 
import folium
from streamlit_folium import st_folium

df_acc = pd.read_csv('https://raw.githubusercontent.com/marsumariann/Fysiikan-projekti/refs/heads/main/Linear_Acceleration.csv')
df_gps = pd.read_csv('https://raw.githubusercontent.com/marsumariann/Fysiikan-projekti/refs/heads/main/Location.csv')

#leikataan alusta paikallaannoloaika
start_time = 7.0
df_gps = df_gps[df_gps['Time (s)']>= start_time].reset_index(drop=True) 
df_acc = df_acc[df_acc['Time (s)']>= start_time].reset_index(drop=True) 



st.title('Päivän liikunta')


# Datan suodatus

from scipy.signal import butter, filtfilt

def butter_lowpass_filter(data, cutoff, fs, nyq, order):
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y

T = np.max(df_acc['Time (s)']) - np.min(df_acc['Time (s)'])
n = len(df_acc['Time (s)'])
fs = n/T
nyq = fs/2
order = 3
cutoff = 1/0.4

df_acc['filter_a_y'] = butter_lowpass_filter(df_acc['Linear Acceleration y (m/s^2)'], cutoff, fs, nyq, order)

plt.figure(figsize=(26,8))
#plt.plot(df_acc['Time (s)'],df_acc['Linear Acceleration y (m/s^2)'])
plt.plot(df_acc['Time (s)'], df_acc['filter_a_y'])

plt.axis([7,40,-5,5])
plt.legend(['Filtered a_y', 'Filtered a_y'])
plt.grid()
plt.xlabel('Time (s)')
plt.ylabel('Filtered a_y (m/s^2)')
st.pyplot(plt.gcf())


#tehospektri
signal = df_acc['Linear Acceleration y (m/s^2)'].values
N = len(signal)
dt = T / N
fourier = np.fft.fft(signal,N)

psd = fourier*np.conj(fourier)/N

freq = np.fft.fftfreq(N,dt)

L = np.arange(1, np.floor(N / 2), dtype='int')

df = pd.DataFrame({
    'Frequency [Hz]': freq[L],
    'Power': psd[L].real
})
df = df[df['Frequency [Hz]'] <= 14]

st.line_chart(df, x='Frequency [Hz]', y='Power')


#- Kuljettu matka (GPS-datasta)

from math import radians, cos, sin, asin, sqrt

def haversine(lon1, lat1, lon2, lat2):
    
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    #haversine formula
    dlon = lon2 -lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2* asin(sqrt(a))
    r = 6371
    return c * r
    
df_gps['distance_calc'] = np.zeros(len(df_gps))
    
for i in range(len(df_gps)-1):
    lon_1 = df_gps['Longitude (°)'][i]
    lon_2 = df_gps['Longitude (°)'][i+1]
    lat_1 = df_gps['Latitude (°)'][i]
    lat_2 = df_gps['Latitude (°)'][i+1]
    df_gps.loc[i+1, 'distance_calc'] =haversine(lon_1, lat_1, lon_2, lat_2)

total_distance = df_gps['distance_calc'].sum()

st.write('Kokonaismatka on :', (total_distance.round(2)),'km')
    

#- Keskinopeus (GPS-datasta)
time_total = df_gps['Time (s)'].iloc[-1] - df_gps['Time (s)'].iloc[0]
keskinopeus_ms = (total_distance * 1000) / time_total

st.write('Keskinopeus on ', (keskinopeus_ms.round(2)), 'm/s')


# Askelmäärä fourier-analyysin perusteella
def step_count(df_acc, acc_col= 'Linear Acceleration y (m/s^2)', time_col='Time (s)'):
    signal = df_acc[acc_col]
    t = df_acc[time_col]
    N = len(signal)
    dt = (np.max(t) - np.min(t))/N
    psd = fourier*np.conj(fourier)/N
    freq = np.fft.fftfreq(N,dt)
    L = np.arange(1,int(N/2))
    f_max = freq[L][psd[L] == np.max(psd[L])][0]
    steps = f_max*(np.max(t) - np.min(t))
    return steps

st.write('Askelmäärä fourier-menetelmällä on :', step_count(df_acc.round(2)) , 'askelta')

#- Askelmäärä laskettuna suodatetusta kiihtyvyysdatasta

nollan_ylitykset = 0

for i in range (n-1):
    if df_acc['filter_a_y'].iloc[i]/df_acc['filter_a_y'].iloc[i+1] <0:
        nollan_ylitykset = nollan_ylitykset + 1
st.write('Askelmäärä laskettuna suodatuksen avulla: ', int(nollan_ylitykset/2), 'askelta')


#- Askelpituus (lasketun askelmäärän ja matkan perusteella)
askelmaara = int(nollan_ylitykset/2)
askelpituus = (total_distance * 100000) / askelmaara

st.write('Askelpituus on', (askelpituus.round(1)), 'cm')

lat1 = df_gps['Latitude (°)'].mean()
lon1 = df_gps['Longitude (°)'].mean()
my_map = folium.Map(location= [lat1,lon1], zoom_start=15)

folium.PolyLine(df_gps[['Latitude (°)', 'Longitude (°)']], color = 'blue', weight= 3.5, opacity= 1).add_to(my_map)
st_map = st_folium(my_map, width = 900, height= 450)
