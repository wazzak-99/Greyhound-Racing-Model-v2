import pandas as pd
import numpy as np

import datetime

import requests
import cloudscraper
from io import StringIO

class race_t:
    def __init__(self, id: int, location: str, date: str, dist: int, rain: int = 0, temp: int = 0, hum: int = 0, times=None):
        self.id = id
        self.location = location
        self.date = date
        self.dist = dist
        self.rain = rain
        self.temp = temp
        self.hum = hum
        self.times = [] if times is None else times
    
    def __repr__(self):
        return f'({self.id}, {self.location}, {self.date})'


HEADERS = {'Accept': 'application/json', 'User-Agent': 'Mozilla/5.0'}

def _get_race_id(meeting_id: int, race_number: int, warn: bool = False) -> int | None:
    """Gets the race ID for Isolynx, given the `meeting_id` and `race_number`.

    Args:
        meeting_id (int): The meeting ID.
        race_number (int): The race number.
        warn (bool, optional): Enable warnings. Defaults to False.

    Returns:
        int | None: the race ID.
    """    
    url = f'https://watchdog.grv.org.au/api/public/form/meeting/{meeting_id}'
    try:
        data = requests.get(url, headers=HEADERS).json()
        if len(data['races']) == 0 and warn:
            print(f"WARNING: data requested at .../meeting/{meeting_id} is empty!")

        for race in data['races']:
            if(race['raceNumber'] == race_number):
                return race['id']
    except:
        if warn:
            print(f"WARNING: failed to fetch data at .../meeting/{meeting_id}!")

def get_race_ids(meeting_id: int, warn: bool = False) -> list[int]:
    """Gets all race IDs for Isolynx, given the `meeting_id`.

    Args:
        meeting_id (int): The meeting ID.
        warn (bool, optional): Enable warnings. Defaults to False.

    Returns:
        list[int]: A list of all race IDs.
    """    
    url = f'https://watchdog.grv.org.au/api/public/form/meeting/{meeting_id}'
    race_ids = []
    try:
        data = requests.get(url, headers=HEADERS).json()
        if len(data['races']) == 0 and warn:
            print(f"WARNING: data requested at .../meeting/{meeting_id} is empty!")

        for race in data['races']:
            if race["id"]: race_ids.append(race["id"])
    except:
        if warn:
            print(f"WARNING: failed to fetch data at .../meeting/{meeting_id}!")
    
    return race_ids

def fetch_wd_api(date: datetime.date) -> dict:
    """Fetches Watchdog public API data for dog races.

    Args:
        date (datetime.date): The date to search from. \
            Watchdog seems to store all upcoming races around a month from this date.

    Returns:
        dict: Dictionary of race names, IDs, etc.
    """    
    formatted_date = date.strftime('%Y-%m-%d')
    url = f'https://watchdog.grv.org.au/api/public/form/calendar-month/{formatted_date}T00:00:00.000Z'
    data = requests.get(url, headers=HEADERS).json()

    return dict(data)

def fetch_wd_isolynx(meeting_id: int, race_number: int, warn: bool = False) -> dict | None:
    """Fetches Isolynx splits data from the Watchdog public API.

    Args:
        meeting_id (int): The meeting ID.
        race_number (int): The race number.
        warn (bool, optional): Enable warnings. Defaults to False.

    Returns:
        dict | None: Dictionary of Isolynx splits data.
    """    
    race_id = _get_race_id(meeting_id, race_number)
    url = f'https://watchdog.grv.org.au/api/public/isolynx/{race_id}/splits'
    try:    
        data = requests.get(url, headers=HEADERS).json()
        if len(data['splits']) == 0 and warn:
            print(f"WARNING: data requested at .../isolynx/{race_id}/splits is empty!")

        return dict(data)
    except:
        if warn:
            print(f"WARNING: failed to fetch data at .../isolynx/{race_id}/splits!")


