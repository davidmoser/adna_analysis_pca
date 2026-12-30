"""Average the ancestry coordinates over place and time and draw them as a movie."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Patch
from mpl_toolkits.basemap import Basemap, maskoceans

INPUT = "data/ancestry.npz"
OUTPUT = "results/ancestry_movie_europe.mp4"

# Width of the averaging, these values predict left out sites best (see validate.py)
DISTANCE_KM = 150
TIME_YEARS = 200
# Colours fade to grey where the summed weight of the nearby samples gets below this
FADE_WEIGHT = 0.3

AGES = np.arange(10000, 99, -25)
FPS = 15
DOT_YEARS = 200  # show the samples of this many years before and after

# The first three components are mapped linearly to red, green and blue, as close as possible to these colours
ANCHORS = {
    "Western hunter-gatherers": (("Luxembourg_Loschbour_Mesolithic", "France_Mesolithic"), (0.10, 0.35, 0.90)),
    "Eastern hunter-gatherers": (("Russia_Karelia_Mesolithic", "Russia_Vologda_Mesolithic"), (0.45, 0.05, 0.60)),
    "Early farmers": (("Turkey_N", "Austria_N_LBK", "Hungary_MN_LBK"), (0.98, 0.80, 0.15)),
    "Steppe herders (Yamnaya)": (("Russia_Rostov_EBA_Yamnaya", "Moldova_EBA_Yamnaya", "Romania_EBA_Yamnaya"),
                                 (0.85, 0.10, 0.20)),
    "Early Iran": (("Iran_GanjDareh_N",), (0.60, 0.35, 0.10)),
    "East Asian": (("Hungary_EarlyAvar-oHighEastAsia",), (0.05, 0.75, 0.70)),
}
NO_DATA = np.array([0.88, 0.88, 0.88])


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(x).astype(np.float32) for x in (lat1, lon1, lat2, lon2))
    h = (np.sin((lat1[:, None] - lat2) / 2) ** 2
         + np.cos(lat1[:, None]) * np.cos(lat2) * np.sin((lon1[:, None] - lon2) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def site_weights(lat, lon, age):
    """Count every site once per period, otherwise single large cemeteries dominate their surroundings."""
    same = (distance_km(lat, lon, lat, lon) < 25) & (np.abs(age[:, None] - age) < 100)
    return 1 / same.sum(axis=1)


def color_map(components, group):
    centers = np.array([components[np.isin(group, groups)].mean(axis=0) for groups, _ in ANCHORS.values()])
    colors = np.array([color for _, color in ANCHORS.values()])
    matrix = np.linalg.lstsq(np.column_stack([centers, np.ones(len(centers))]), colors, rcond=None)[0]

    def to_color(c):
        return np.clip(c @ matrix[:3] + matrix[3], 0, 1)

    return to_color, dict(zip(ANCHORS, to_color(centers)))


def main(ages, output):
    data = np.load(INPUT)
    components, age = data["components"][:, :3], data["age"]
    to_color, legend = color_map(components, data["group"])

    site_weight = site_weights(data["lat"], data["lon"], age)

    fig = plt.figure(figsize=(12.8, 9.6), dpi=100)
    ax = fig.add_axes([0.01, 0.07, 0.98, 0.86])
    m = Basemap(projection="lcc", lat_0=50, lon_0=16, lat_1=40, lat_2=62, width=5.4e6, height=4.4e6, resolution="l",
                ax=ax)
    m.drawcoastlines(linewidth=0.6, color="0.3")
    m.drawcountries(linewidth=0.4, color="0.55")

    # The averages are smooth, so a coarse grid is enough. The sea is drawn over it in higher resolution.
    x, y = np.meshgrid(np.linspace(m.xmin, m.xmax, 180), np.linspace(m.ymin, m.ymax, 147))
    lon, lat = m(x, y, inverse=True)
    near = np.exp(-0.5 * (distance_km(lat.ravel(), lon.ravel(), data["lat"], data["lon"]) / DISTANCE_KM) ** 2)
    x, y = np.meshgrid(np.linspace(m.xmin, m.xmax, 1080), np.linspace(m.ymin, m.ymax, 880))
    lon, lat = m(x, y, inverse=True)
    sea = np.ma.getmaskarray(maskoceans(lon, lat, np.zeros_like(lon), inlands=True, resolution="l", grid=1.25))
    overlay = np.ones((*sea.shape, 4))
    overlay[..., 3] = sea

    extent = (m.xmin, m.xmax, m.ymin, m.ymax)
    image = ax.imshow(np.zeros((147, 180, 3)), extent=extent, origin="lower", interpolation="bilinear", zorder=0)
    ax.imshow(overlay, extent=extent, origin="lower", interpolation="nearest", zorder=0.5)
    dot_x, dot_y = m(data["lon"], data["lat"])
    dots = ax.scatter([], [], s=16, edgecolors="black", linewidths=0.5, zorder=3)
    title = fig.text(0.5, 0.945, "", ha="center", fontsize=22)
    fig.legend(handles=[Patch(color=color, label=name) for name, color in legend.items()]
               + [Patch(color=NO_DATA, label="No samples nearby")], loc="lower center", ncol=7, frameon=False,
               fontsize=9.5, columnspacing=1.2, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.012, f"Local average over about {DISTANCE_KM} km and {TIME_YEARS} years. Dots: individual samples. "
             "Data: AADR v66.p1", ha="center", fontsize=9, color="0.35")

    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    with writer.saving(fig, output, dpi=100):
        for a in ages:
            in_time = site_weight * np.exp(-0.5 * ((age - a) / TIME_YEARS) ** 2)
            weight = near @ in_time
            mean = near @ (in_time[:, None] * components) / np.maximum(weight, 1e-12)[:, None]
            strength = (weight / (weight + FADE_WEIGHT))[:, None]
            image.set_data((strength * to_color(mean) + (1 - strength) * NO_DATA).reshape(147, 180, 3))

            show = np.abs(age - a) <= DOT_YEARS
            dots.set_offsets(np.column_stack([dot_x[show], dot_y[show]]))
            dots.set_facecolors(to_color(components[show]))
            year = 1950 - a
            title.set_text(f"{a:,} years ago   ({abs(year)} {'AD' if year > 0 else 'BC'})")
            writer.grab_frame()
    print(f"Saved {output}")


if __name__ == "__main__":
    main(AGES, OUTPUT)
