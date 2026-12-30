"""Predict each person from the others nearby in place and time, never from the same site."""
import numpy as np

from create_movie import DISTANCE_KM, INPUT, TIME_YEARS, distance_km, site_weights

SAME_SITE_KM = 25

data = np.load(INPUT)
components, age, lat, lon = data["components"][:, :3], data["age"], data["lat"], data["lon"]
distance = distance_km(lat, lon, lat, lon)
time = np.abs(age[:, None] - age).astype(np.float32)
other_site = distance > SAME_SITE_KM
site_weight = site_weights(lat, lon, age)


def explained(x, prediction):
    return 1 - ((x - prediction) ** 2).sum() / ((x - x.mean(axis=0)) ** 2).sum()


def predict(km, years):
    weight = (np.exp(-0.5 * (distance / km) ** 2 - 0.5 * (time / years) ** 2) + 1e-12) * other_site * site_weight
    return weight @ components / weight.sum(axis=1)[:, None]


print("Share of the differences between people that is predicted")
for km in (75, 150, 300, 600):
    print(f"{km} km:", ", ".join(f"{years} years {explained(components, predict(km, years)):.2f}"
                                 for years in (100, 200, 400, 800)))

best = predict(DISTANCE_KM, TIME_YEARS)
print(f"{DISTANCE_KM} km, {TIME_YEARS} years, by age")
for start, stop in ((100, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 6000), (6000, 8000),
                    (8000, 10000)):
    now = (age >= start) & (age < stop)
    print(f"{start}-{stop}: {explained(components[now], best[now]):.2f} ({now.sum()} people)")
