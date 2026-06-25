import pandas as pd
import numpy as np

import datetime

import requests
import cloudscraper
from io import StringIO

HEADERS = {'Accept': 'application/json', 'User-Agent': 'Mozilla/5.0'}

def _get_meeting_id(race_id: int, race_number: int, warn: bool = False) -> int:
    """
    Gets the meeting ID for Isolynx, given the `race_id` and `race_number`.

    Returns an integer.
    """
    url = f'https://watchdog.grv.org.au/api/public/form/meeting/{race_id}'
    try:
        data = requests.get(url, headers=HEADERS).json()
        if len(data['races']) == 0 and warn:
            print(f"WARNING: data requested at .../meeting/{race_id} is empty!")

        for race in data['races']:
            if(race['raceNumber'] == race_number):
                return race['id']
    except:
        if warn:
            print(f"WARNING: failed to fetch data at .../meeting/{race_id}!")



def fetch_wd_api(date: datetime.date) -> dict:
    """
    Fetches Watchdog public API data for dog races.

    Returns a dictionary of race names, ids, etc.
    """
    formatted_date = date.strftime('%Y-%m-%d')
    url = f'https://watchdog.grv.org.au/api/public/form/calendar-month/{formatted_date}T00:00:00.000Z'
    data = requests.get(url, headers=HEADERS).json()

    return dict(data)

def fetch_wd_isolynx(race_id: int, race_number: int, warn: bool = False) -> dict:
    """
    Fetches Isolynx splits data from the Watchdog public API.

    Returns a dictionary.
    """
    meeting_id = _get_meeting_id(race_id, race_number)
    url = f'https://watchdog.grv.org.au/api/public/isolynx/{meeting_id}/splits'
    try:
        data = requests.get(url, headers=HEADERS).json()
        if len(data['splits']) == 0 and warn:
            print(f"WARNING: data requested at .../isolynx/{meeting_id}/splits is empty!")

        return dict(data)
    except:
        if warn:
            print(f"WARNING: failed to fetch data at .../isolynx/{meeting_id}/splits!")


    