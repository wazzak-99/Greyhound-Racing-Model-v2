import requests
import cloudscraper
from io import StringIO
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup

HEADERS = {'Accept': 'application/json', 'User-Agent': 'Mozilla/5.0'}

def get_rain(date: str, location: str):
    df = pd.read_csv(Path('C:/Users/ratat/OneDrive/Documents/GitHub/Greyhound-Racing-Model-v2/research/weather/location_search.csv'))
    tag = df[df['TRACK'] == location]['TAG'].iloc[0]
    url = f"https://www.timeanddate.com/scripts/cityajax.php?n={tag}&mode=historic&hd={date.replace('-','')}&month={date[5:7]}&year={date[:4]}&json=1"
    data = requests.get(url, headers=HEADERS)
    return data

print(get_rain("2025-10-02", "Sandown Park"))