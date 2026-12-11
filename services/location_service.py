import json
import math
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Optional


class LocationInsightService:
    USER_AGENT = "SehatMeta/1.0 (multilingual healthcare companion)"

    WMO_WEATHER_CODES = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Foggy",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        61: "Light rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Light snow",
        73: "Moderate snow",
        75: "Heavy snow",
        80: "Rain showers",
        81: "Moderate rain showers",
        82: "Heavy rain showers",
        95: "Thunderstorm",
        96: "Thunderstorm with hail",
        99: "Severe thunderstorm with hail",
    }

    SYMPTOM_SPECIALTY_MAP = [
        (("bone", "fracture", "joint", "back pain", "knee", "leg pain"), ("orthopedic doctor", "Orthopedic / bone specialist")),
        (("chest pain", "heart", "bp", "pressure"), ("cardiologist", "Cardiology / heart care")),
        (("pregnancy", "period", "women", "delivery"), ("gynecologist", "Gynecology / maternity care")),
        (("child", "baby", "pediatric", "kid"), ("child specialist", "Pediatrics / child care")),
        (("cough", "breathing", "asthma", "lung"), ("lung specialist", "Pulmonology / breathing care")),
        (("skin", "itching", "rash"), ("dermatologist", "Dermatology / skin care")),
        (("stomach", "vomit", "gas", "loose motion"), ("gastroenterologist", "Gastro / digestive care")),
    ]

    def search_healthcare(self, location: str, symptoms: str) -> dict[str, object]:
        geocoded = self._geocode(location)
        specialty_query, consultation_reason = self._detect_specialty(symptoms)
        if not geocoded:
            return {
                "center": None,
                "specialty_query": specialty_query,
                "consultation_reason": consultation_reason,
                "places": [],
                "map_query": f"{specialty_query} near {location}".strip(),
            }

        places = self._search_overpass_healthcare(
            geocoded["lat"],
            geocoded["lon"],
            specialty_query,
            location,
        )
        ranked_places = self._rank_places(places, geocoded["lat"], geocoded["lon"])
        return {
            "center": geocoded,
            "specialty_query": specialty_query,
            "consultation_reason": consultation_reason,
            "places": ranked_places[:10],
            "map_query": f"{specialty_query} near {location}".strip(),
        }

    def search_local_risks(self, location: str) -> dict[str, object]:
        geocoded = self._geocode(location)
        if not geocoded:
            return {"center": None, "risks": []}

        query = f"""
        [out:json][timeout:25];
        (
          node(around:7000,{geocoded['lat']},{geocoded['lon']})["landuse"="industrial"];
          way(around:7000,{geocoded['lat']},{geocoded['lon']})["landuse"="industrial"];
          node(around:7000,{geocoded['lat']},{geocoded['lon']})["man_made"="works"];
          way(around:7000,{geocoded['lat']},{geocoded['lon']})["man_made"="works"];
          node(around:7000,{geocoded['lat']},{geocoded['lon']})["amenity"="waste_transfer_station"];
          way(around:7000,{geocoded['lat']},{geocoded['lon']})["amenity"="waste_transfer_station"];
        );
        out center tags;
        """
        data = self._http_json(
            "https://overpass-api.de/api/interpreter",
            data=query.encode("utf-8"),
            default={"elements": []},
        )
        risks: list[dict[str, object]] = []
        for element in data.get("elements", []):
            tags = element.get("tags", {})
            lat = element.get("lat") or element.get("center", {}).get("lat")
            lon = element.get("lon") or element.get("center", {}).get("lon")
            if lat is None or lon is None:
                continue
            name = tags.get("name") or tags.get("operator") or tags.get("industrial") or "Industrial or waste site"
            risk_type = tags.get("landuse") or tags.get("man_made") or tags.get("amenity") or "risk"
            risks.append(
                {
                    "name": name,
                    "type": risk_type,
                    "lat": float(lat),
                    "lon": float(lon),
                    "distance_km": round(self._distance_km(geocoded["lat"], geocoded["lon"], float(lat), float(lon)), 1),
                }
            )

        risks.sort(key=lambda item: item["distance_km"])
        return {"center": geocoded, "risks": risks[:10]}

    def get_weather(
        self,
        location: str = "",
        lat: Optional[float] = None,
        lon: Optional[float] = None,
    ) -> dict[str, object]:
        display_name = ""
        resolved_lat: Optional[float] = None
        resolved_lon: Optional[float] = None

        if lat is not None and lon is not None:
            resolved_lat = float(lat)
            resolved_lon = float(lon)
            display_name = self._reverse_geocode(resolved_lat, resolved_lon) or f"{resolved_lat:.3f}, {resolved_lon:.3f}"
        elif location and location.strip():
            geocoded = self._geocode(location.strip())
            if not geocoded:
                return {
                    "error": "Could not locate that place. Please verify the city or village name and try again.",
                    "unavailable": False,
                }
            resolved_lat = geocoded["lat"]
            resolved_lon = geocoded["lon"]
            display_name = geocoded["display_name"]
        else:
            return {}

        url = (
            "https://api.open-meteo.com/v1/forecast?"
            f"latitude={resolved_lat}&longitude={resolved_lon}"
            "&current=temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
            "&timezone=auto"
        )
        data = self._http_json(url)
        current = data.get("current", {}) if isinstance(data, dict) else {}
        daily = data.get("daily", {}) if isinstance(data, dict) else {}
        if not current or current.get("temperature_2m") is None:
            return {
                "location": display_name,
                "error": "Live weather data is temporarily unavailable. Please check your connection and try again.",
                "unavailable": True,
            }

        weather_code = current.get("weather_code")
        condition_label = self.WMO_WEATHER_CODES.get(weather_code, "Current conditions")
        air_quality = self._get_air_quality(resolved_lat, resolved_lon)
        observed_time = current.get("time") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        fetched_at = datetime.now().strftime("%d %b %Y, %I:%M %p")

        return {
            "location": display_name,
            "lat": resolved_lat,
            "lon": resolved_lon,
            "condition": condition_label,
            "updated_at": fetched_at,
            "observed_time": observed_time,
            "current": current,
            "today": {
                "max_temp": self._safe_index(daily.get("temperature_2m_max"), 0),
                "min_temp": self._safe_index(daily.get("temperature_2m_min"), 0),
                "rain_chance": self._safe_index(daily.get("precipitation_probability_max"), 0),
            },
            "air_quality": air_quality,
        }

    def _get_air_quality(self, lat: float, lon: float) -> Optional[dict[str, object]]:
        url = (
            "https://air-quality-api.open-meteo.com/v1/air-quality?"
            f"latitude={lat}&longitude={lon}"
            "&current=us_aqi,pm2_5,pm10"
            "&timezone=auto"
        )
        data = self._http_json(url, default={})
        current = data.get("current", {}) if isinstance(data, dict) else {}
        us_aqi = current.get("us_aqi")
        pm25 = current.get("pm2_5")
        pm10 = current.get("pm10")
        if not isinstance(us_aqi, (int, float)) and not isinstance(pm25, (int, float)):
            return None

        level, advice = self._classify_aqi(us_aqi)
        return {
            "us_aqi": us_aqi,
            "pm2_5": pm25,
            "pm10": pm10,
            "level": level,
            "advice": advice,
        }

    def _classify_aqi(self, us_aqi) -> tuple[str, str]:
        if not isinstance(us_aqi, (int, float)):
            return "Available", "Air particle readings are available below."
        if us_aqi <= 50:
            return "Good", "Air quality is clean and generally comfortable for outdoor activity."
        if us_aqi <= 100:
            return "Moderate", "Air quality is acceptable; unusually sensitive individuals should monitor symptoms."
        if us_aqi <= 150:
            return "Unhealthy for Sensitive Groups", "People with asthma, children, and older adults should reduce prolonged outdoor exertion."
        if us_aqi <= 200:
            return "Unhealthy", "Air pollution is elevated. Limit outdoor exercise and consider wearing a well-fitting mask outdoors."
        return "Very Unhealthy", "Air quality is poor. Stay indoors where possible, keep windows closed, and protect respiratory health."

    def build_weather_precautions(self, weather: dict[str, object], conditions: str = "") -> list[str]:
        if not weather or weather.get("error"):
            return [
                "Live weather conditions could not be loaded right now. "
                "Please verify your location or try again when connected."
            ]

        current = weather.get("current", {})
        today = weather.get("today", {})
        air_quality = weather.get("air_quality") or {}
        precautions: list[str] = []
        temp = current.get("temperature_2m")
        apparent = current.get("apparent_temperature")
        humidity = current.get("relative_humidity_2m")
        rain_chance = today.get("rain_chance")
        wind_speed = current.get("wind_speed_10m")
        weather_code = current.get("weather_code")
        us_aqi = air_quality.get("us_aqi")

        effective_temp = apparent if isinstance(apparent, (int, float)) else temp

        if (isinstance(temp, (int, float)) and temp >= 32) or (isinstance(effective_temp, (int, float)) and effective_temp >= 35):
            precautions.append(
                "Hot weather today: Drink sufficient safe water regularly, avoid prolonged exposure to strong afternoon sunlight, "
                "wear light breathable clothing, and watch for dizziness or fatigue."
            )
        elif isinstance(temp, (int, float)) and temp <= 18:
            precautions.append(
                "Cool or cold weather today: Wear warm layered clothing, keep children and older adults comfortably warm, "
                "and take extra care if cold air triggers joint discomfort or breathing issues."
            )

        is_rainy_code = isinstance(weather_code, int) and weather_code in {51, 53, 55, 61, 63, 65, 80, 81, 82, 95, 96, 99}
        if (isinstance(rain_chance, (int, float)) and rain_chance >= 50) or is_rainy_code:
            precautions.append(
                "Rainy conditions expected: Carry an umbrella, avoid unnecessary exposure to heavy rain or waterlogged areas, "
                "and maintain safe boiled/filtered drinking water and food hygiene."
            )

        if isinstance(humidity, (int, float)) and humidity >= 80 and isinstance(temp, (int, float)) and temp >= 28:
            precautions.append(
                "High humidity with warmth: Sweat evaporates slower in humid weather, so rest in shade and stay hydrated."
            )

        if isinstance(wind_speed, (int, float)) and wind_speed >= 22:
            precautions.append(
                "Stronger winds today: Dust exposure may increase outdoors; protective eyewear or a clean mask can help along dusty roads."
            )

        if isinstance(us_aqi, (int, float)) and us_aqi > 100:
            precautions.append(
                f"Air Quality Alert (US AQI {int(round(us_aqi))} - {air_quality.get('level', 'Elevated')}): "
                "Reduce prolonged outdoor exertion and wear a mask outdoors if needed, especially for asthma or breathing concerns."
            )

        lowered_cond = (conditions or "").lower()
        if any(term in lowered_cond for term in ("asthma", "copd", "breath", "lung", "allergy")):
            precautions.append(
                "Respiratory note: Keep any prescribed rescue inhaler handy as instructed by your doctor and avoid smoky or dusty streets."
            )

        if not precautions:
            precautions.append(
                "Weather conditions look mild today. Maintain regular hydration, clean food and water habits, and comfortable outdoor pacing."
            )

        return precautions

    def _detect_specialty(self, symptoms: str) -> tuple[str, str]:
        lowered = (symptoms or "").lower()
        for keywords, result in self.SYMPTOM_SPECIALTY_MAP:
            if any(keyword in lowered for keyword in keywords):
                return result
        return "general hospital", "General medicine / physician consultation is a reasonable first step for the described symptoms."

    def _search_overpass_healthcare(self, lat: float, lon: float, specialty_query: str, location: str) -> list[dict[str, object]]:
        query = f"""
        [out:json][timeout:25];
        (
          node(around:8000,{lat},{lon})["amenity"~"hospital|clinic|doctors"];
          way(around:8000,{lat},{lon})["amenity"~"hospital|clinic|doctors"];
          node(around:8000,{lat},{lon})["healthcare"];
          way(around:8000,{lat},{lon})["healthcare"];
        );
        out center tags;
        """
        data = self._http_json(
            "https://overpass-api.de/api/interpreter",
            data=query.encode("utf-8"),
            default={"elements": []},
        )
        places: list[dict[str, object]] = []
        specialty_terms = specialty_query.lower().split()
        for element in data.get("elements", []):
            tags = element.get("tags", {})
            element_lat = element.get("lat") or element.get("center", {}).get("lat")
            element_lon = element.get("lon") or element.get("center", {}).get("lon")
            if element_lat is None or element_lon is None:
                continue

            searchable = " ".join(str(value) for value in tags.values()).lower()
            score = 0
            if tags.get("amenity") == "hospital":
                score += 4
            elif tags.get("amenity") == "clinic":
                score += 3
            elif tags.get("amenity") == "doctors":
                score += 2
            if any(term in searchable for term in specialty_terms if len(term) > 2):
                score += 5

            places.append(
                {
                    "name": tags.get("name") or "Unnamed healthcare place",
                    "type": tags.get("amenity") or tags.get("healthcare") or "healthcare",
                    "specialty": tags.get("healthcare:speciality") or tags.get("healthcare:specialty") or specialty_query,
                    "opening_hours": tags.get("opening_hours") or "Check live map for timings",
                    "phone": tags.get("phone") or tags.get("contact:phone") or "Not listed",
                    "website": tags.get("website") or tags.get("contact:website") or "",
                    "address": self._build_address(tags, location),
                    "lat": float(element_lat),
                    "lon": float(element_lon),
                    "score": score,
                    "reason": self._consult_reason_for_type(tags.get("amenity") or tags.get("healthcare") or "", specialty_query),
                }
            )
        return places

    def _rank_places(self, places: list[dict[str, object]], origin_lat: float, origin_lon: float) -> list[dict[str, object]]:
        for item in places:
            item["distance_km"] = round(self._distance_km(origin_lat, origin_lon, item["lat"], item["lon"]), 1)
            item["rank"] = item["score"] - item["distance_km"] * 0.15
        return sorted(places, key=lambda item: item["rank"], reverse=True)

    def _consult_reason_for_type(self, place_type: str, specialty_query: str) -> str:
        place_type = place_type.lower()
        if "hospital" in place_type:
            return f"Suitable if symptoms need full hospital support, tests, scans, or emergency review. Specialty focus: {specialty_query}."
        if "clinic" in place_type:
            return f"Useful for first consultation and follow-up care related to {specialty_query}."
        return f"May help for outpatient review related to {specialty_query}."

    def _build_address(self, tags: dict[str, object], fallback_location: str) -> str:
        parts = [
            tags.get("addr:housename"),
            tags.get("addr:street"),
            tags.get("addr:suburb"),
            tags.get("addr:city"),
        ]
        address = ", ".join(str(part) for part in parts if part)
        return address or fallback_location or "Address not listed"

    def _geocode(self, location: str):
        if not location:
            return None
        url = (
            "https://nominatim.openstreetmap.org/search?"
            + urllib.parse.urlencode({"q": location, "format": "jsonv2", "limit": 1})
        )
        data = self._http_json(url, default=[])
        if not data:
            return None
        first = data[0]
        return {
            "lat": float(first["lat"]),
            "lon": float(first["lon"]),
            "display_name": first.get("display_name", location),
        }

    def _reverse_geocode(self, lat: float, lon: float) -> Optional[str]:
        url = (
            "https://nominatim.openstreetmap.org/reverse?"
            + urllib.parse.urlencode({"lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "format": "jsonv2"})
        )
        data = self._http_json(url, default={})
        if not isinstance(data, dict):
            return None
        address = data.get("address") or {}
        parts = [
            address.get("suburb") or address.get("village") or address.get("town") or address.get("city"),
            address.get("state_district") or address.get("state"),
            address.get("country"),
        ]
        short_name = ", ".join(str(p) for p in parts if p)
        return short_name or data.get("display_name")

    def _http_json(self, url: str, data: bytes = None, default=None):
        request = urllib.request.Request(
            url,
            data=data,
            headers={"User-Agent": self.USER_AGENT},
        )
        for attempt in range(2):
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    return json.loads(response.read().decode("utf-8"))
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, socket.timeout, json.JSONDecodeError):
                if attempt == 0:
                    time.sleep(0.35)
                    continue
                return default if default is not None else {}
        return default if default is not None else {}

    def _distance_km(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        radius = 6371
        d_lat = math.radians(lat2 - lat1)
        d_lon = math.radians(lon2 - lon1)
        a = (
            math.sin(d_lat / 2) ** 2
            + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
        )
        return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    def _safe_index(self, values: list, index: int):
        if isinstance(values, list) and len(values) > index:
            return values[index]
        return None
