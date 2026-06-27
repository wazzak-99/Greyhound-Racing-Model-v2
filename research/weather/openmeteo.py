import openmeteo_requests

import pandas as pd
import requests_cache
from retry_requests import retry

def get_weather_data():
	location_search = pd.read_csv('location_search.csv')
	# Setup the Open-Meteo API client with cache and retry on error
	cache_session = requests_cache.CachedSession('.cache', expire_after = -1)
	retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
	openmeteo = openmeteo_requests.Client(session = retry_session)

	# Make sure all required weather variables are listed here
	# The order of variables in hourly or daily is important to assign them correctly below
	url = "https://archive-api.open-meteo.com/v1/archive"
	params = {
		"latitude": location_search['LAT'].tolist(),
		"longitude": location_search['LONG'].tolist(),
		"start_date": "2025-01-01",
		"end_date": "2025-12-31",
		"hourly": ["temperature_2m", "relative_humidity_2m", "rain"],
	}
	responses = openmeteo.weather_api(url, params = params)

	return responses, location_search

def rain_score(date, location, responses, location_search):
	# Process first location. Add a for-loop for multiple locations or weather models
	response = responses[responses.index[responses['TRACK'] == location].tolist()[0]]

	# Process hourly data. The order of variables needs to be the same as requested.
	hourly = response.Hourly()
	hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()
	hourly_relative_humidity_2m = hourly.Variables(1).ValuesAsNumpy()
	hourly_rain = hourly.Variables(2).ValuesAsNumpy()

	hourly_data = {
		"date": pd.date_range(
			start = pd.to_datetime(hourly.Time(), unit = "s", utc = True),
			end =  pd.to_datetime(hourly.TimeEnd(), unit = "s", utc = True),
			freq = pd.Timedelta(seconds = hourly.Interval()),
			inclusive = "left"
		)
	}

	hourly_data["temperature_2m"] = hourly_temperature_2m
	hourly_data["relative_humidity_2m"] = hourly_relative_humidity_2m
	hourly_data["rain"] = hourly_rain

	hourly_dataframe = pd.DataFrame(data = hourly_data)
	print("\nHourly data\n", hourly_dataframe)