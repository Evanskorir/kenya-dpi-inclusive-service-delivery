"""Map FinAccess direct county estimates without changing their denominators."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon as MplPolygon, Rectangle
from matplotlib.colors import ListedColormap
import matplotlib.patheffects as path_effects
import geopandas as gpd
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union, nearest_points
import re
import math



class _CountyMapStyle:
    COVARIATE_CLASS_COLORS = ("#ffe9a0", "#ffc06a", "#ff9249", "#ff633d", "#f51c3a")

    @staticmethod
    def _kenya_outline_geometry(county_gdf):
        return unary_union(county_gdf.geometry)


    @staticmethod
    def _style_label(text_object, halo_width=1.3):
        text_object.set_path_effects(
            [
                path_effects.Stroke(linewidth=halo_width, foreground="white"),
                path_effects.Normal(),
            ]
        )


    @staticmethod
    def _plot_national_outline(ax, county_gdf, linewidth=1.45):
        outline = unary_union(county_gdf.geometry)
        if outline.geom_type == "Polygon":
            polygons = [outline]
        elif outline.geom_type == "MultiPolygon":
            polygons = list(outline.geoms)
        else:
            polygons = []
        for polygon in polygons:
            x, y = polygon.exterior.xy
            ax.plot(x, y, color="0.05", linewidth=linewidth, zorder=40)


    def _add_indian_ocean(self, ax, county_gdf):
        """
        Add the Indian Ocean as a narrow southeast
        coastal wedge similar to the IEBC reference map.

        Kenya land is removed from the polygon so the
        ocean cannot cover terrestrial areas.
        """
        kenya = self._kenya_outline_geometry(county_gdf)
        ocean_base = Polygon(
            [
                (40.45, -1.55),
                (41.5, -1.75),
                (41.2, -5.05),
                (39.3, -4.95),
                (39.35, -4.45),
                (39.55, -3.95),
                (39.75, -3.2),
                (40.1, -2.35),
            ]
        )
        ocean_geometry = ocean_base.difference(kenya)
        ocean_gdf = gpd.GeoDataFrame({"geometry": [ocean_geometry]}, crs="EPSG:4326")
        ocean_gdf.plot(
            ax=ax,
            facecolor="#BFDDF4",
            edgecolor="0.35",
            linewidth=0.35,
            alpha=0.9,
            zorder=-10,
        )
        label = ax.text(
            40.75,
            -3.55,
            "INDIAN\nOCEAN",
            fontsize=6.5,
            ha="center",
            va="center",
            style="italic",
            color="0.20",
            zorder=70,
        )
        self._style_label(label, halo_width=1.6)


    @staticmethod
    def _add_compass(ax, x=0.925, y=0.515, size=0.03):
        """
        Compact compass positioned at middle-right,
        similar to the IEBC national map.
        """
        transform = ax.transAxes
        ax.text(
            x,
            y + size * 1.55,
            "N",
            transform=transform,
            ha="center",
            va="center",
            fontsize=8,
            weight="bold",
            zorder=150,
        )
        ax.plot(
            [x, x],
            [y - size * 0.9, y + size * 0.9],
            transform=transform,
            color="black",
            linewidth=0.8,
            zorder=140,
        )
        ax.plot(
            [x - size * 0.9, x + size * 0.9],
            [y, y],
            transform=transform,
            color="black",
            linewidth=0.8,
            zorder=140,
        )
        north = MplPolygon(
            [
                (x, y + size * 1.25),
                (x - size * 0.2, y + size * 0.04),
                (x + size * 0.2, y + size * 0.04),
            ],
            transform=transform,
            closed=True,
            facecolor="black",
            edgecolor="black",
            linewidth=0.6,
            zorder=150,
        )
        ax.add_patch(north)
        south = MplPolygon(
            [
                (x, y - size * 1.05),
                (x - size * 0.16, y - size * 0.02),
                (x + size * 0.16, y - size * 0.02),
            ],
            transform=transform,
            closed=True,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=150,
        )
        ax.add_patch(south)
        east = MplPolygon(
            [
                (x + size * 0.95, y),
                (x + size * 0.03, y + size * 0.13),
                (x + size * 0.03, y - size * 0.13),
            ],
            transform=transform,
            closed=True,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=150,
        )
        ax.add_patch(east)
        west = MplPolygon(
            [
                (x - size * 0.95, y),
                (x - size * 0.03, y + size * 0.13),
                (x - size * 0.03, y - size * 0.13),
            ],
            transform=transform,
            closed=True,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=150,
        )
        ax.add_patch(west)


    def _finish_covariate_figure(self, fig, ax, counties, labels):
        minx, miny, maxx, maxy = counties.total_bounds
        width, height = (maxx - minx, maxy - miny)
        ax.set_xlim(minx - 0.055 * width, maxx + 0.09 * width)
        ax.set_ylim(miny - 0.045 * height, maxy + 0.045 * height)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        self._add_compass(ax=ax, x=0.94, y=0.85, size=0.025)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.legend(
            handles=[
                Patch(facecolor=color, edgecolor="0.55", label=label)
                for color, label in zip(self.COVARIATE_CLASS_COLORS, labels)
            ],
            loc="lower left",
            bbox_to_anchor=(0.055, 0.105),
            frameon=False,
            ncol=1,
            fontsize=9,
            handlelength=1.6,
            labelspacing=0.35,
        )
        fig.subplots_adjust(left=0.015, right=0.79, bottom=0.13, top=0.99)
        self._add_covariate_scale_bar(fig, ax, counties)


    @staticmethod
    def _add_covariate_scale_bar(fig, ax, counties, total_km=200):
        """Place a calibrated east-west scale beside the five-class legend."""
        minx, miny, maxx, maxy = counties.total_bounds
        latitude = (miny + maxy) / 2
        km_per_degree = 111.32 * math.cos(math.radians(latitude))
        degrees = total_km / km_per_degree
        fig.canvas.draw()
        transform = fig.transFigure.inverted().transform
        x0, _ = transform(ax.transData.transform((minx, miny)))
        x1, _ = transform(ax.transData.transform((minx + degrees, miny)))
        full_width = x1 - x0
        left, y, bar_height = (0.061, 0.249, 0.009)
        for index in range(2):
            fig.add_artist(
                Rectangle(
                    (left + index * full_width / 2, y),
                    full_width / 2,
                    bar_height,
                    transform=fig.transFigure,
                    facecolor="black" if index == 0 else "white",
                    edgecolor="black",
                    linewidth=0.8,
                    zorder=150,
                )
            )
        for fraction, label in (
            (0, "0"),
            (0.5, str(total_km // 2)),
            (1, f"{total_km} km"),
        ):
            fig.text(
                left + fraction * full_width,
                y + bar_height + 0.006,
                label,
                transform=fig.transFigure,
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="black",
                zorder=151,
            )


    @staticmethod
    def _annotate_covariate_values(fig, ax, regions, column, radiance):
        """Label larger counties, call out western/coastal counties, index the rest."""
        areas = regions.to_crs("EPSG:6933").geometry.area
        cutoff = float(areas.quantile(0.38))
        small = []
        callout_names = {
            "transnzoia",
            "bungoma",
            "busia",
            "siaya",
            "homabay",
            "migori",
            "mombasa",
        }
        minx, miny, maxx, maxy = regions.total_bounds
        width, height = (maxx - minx, maxy - miny)
        ordered = regions.assign(_area=areas.to_numpy()).sort_values("County")
        callout_rows = [
            row
            for _, row in ordered.iterrows()
            if re.sub("[^a-z]", "", str(row["County"]).lower()) in callout_names
        ]
        western = sorted(
            (
                row
                for row in callout_rows
                if re.sub("[^a-z]", "", str(row["County"]).lower()) != "mombasa"
            ),
            key=lambda row: -row.geometry.representative_point().y,
        )
        west_y = {}
        previous = None
        for row in western:
            y = row.geometry.representative_point().y
            y = min(y, previous - 0.047 * height) if previous is not None else y
            west_y[str(row["County"])] = y
            previous = y
        for _, row in ordered.iterrows():
            name = str(row["County"])
            value = float(row[column])
            number = str(row["_label_value"]) if "_label_value" in row.index else ("—" if not np.isfinite(value) else (f"{value:.1f}" if radiance else f"{value * 100:.1f}%"))
            point = row.geometry.representative_point()
            key = re.sub("[^a-z]", "", name.lower())
            if key in callout_names:
                if key in {"transnzoia", "bungoma"}:
                    bounds = row.geometry.bounds
                    shift = 0.08 if key == "transnzoia" else -0.04
                    target = Point(point.x, point.y + shift * (bounds[3] - bounds[1]))
                    if not row.geometry.covers(target):
                        target = point
                    x = bounds[0] - 0.03 * width
                    y = target.y
                    ax.plot(
                        [x + 0.004 * width, target.x],
                        [y, target.y],
                        color="#303030",
                        linewidth=1.0,
                        zorder=65,
                        clip_on=False,
                        solid_capstyle="round",
                    )
                    ax.text(
                        x - 0.006 * width,
                        y + 0.005 * height,
                        name,
                        ha="right",
                        va="bottom",
                        fontsize=7.5,
                        weight="bold",
                        color="black",
                        clip_on=False,
                        zorder=66,
                    )
                    ax.text(
                        x - 0.006 * width,
                        y + 0.003 * height,
                        number,
                        ha="right",
                        va="top",
                        fontsize=7.4,
                        color="black",
                        clip_on=False,
                        zorder=66,
                    )
                    continue
                x, y = (
                    (row.geometry.bounds[2] + 0.018 * width, point.y - 0.015 * height)
                    if key == "mombasa"
                    else (row.geometry.bounds[0] - 0.009 * width, west_y[name])
                )
                edge = nearest_points(row.geometry.boundary, Point(x, y))[0]
                endpoint = Point(
                    edge.x + 0.68 * (point.x - edge.x),
                    edge.y + 0.68 * (point.y - edge.y),
                )
                if not row.geometry.covers(endpoint):
                    endpoint = point
                start_x = x - 0.004 * width if key == "mombasa" else x + 0.004 * width
                start_y = y + 0.008 * height
                ax.plot(
                    [start_x, endpoint.x],
                    [start_y, endpoint.y],
                    color="#303030",
                    linewidth=1.0,
                    zorder=65,
                    clip_on=False,
                )
                align = "left" if key == "mombasa" else "right"
                offset = 0.006 * width if key == "mombasa" else -0.006 * width
                ax.text(
                    x + offset,
                    y + 0.005 * height,
                    name,
                    ha=align,
                    va="bottom",
                    fontsize=7.5,
                    weight="bold",
                    color="black",
                    clip_on=False,
                    zorder=66,
                )
                ax.text(
                    x + offset,
                    y + 0.003 * height,
                    number,
                    ha=align,
                    va="top",
                    fontsize=7.4,
                    color="black",
                    clip_on=False,
                    zorder=66,
                )
                continue
            if row["_area"] < cutoff or key in {"nyandarua", "nyeri", "nakuru", "uasingishu", "baringo", "meru"}:
                small.append((name, number))
                ax.text(
                    point.x,
                    point.y,
                    str(len(small)),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="black",
                    weight="bold",
                    zorder=60,
                )
            else:
                label = ax.annotate(
                    name,
                    (point.x, point.y),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    color="black",
                    weight="bold",
                    zorder=60,
                )
                label.set_path_effects(
                    [path_effects.withStroke(linewidth=0.7, foreground="white")]
                )
                ax.annotate(
                    number,
                    (point.x, point.y),
                    xytext=(0, -2),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=7.2,
                    color="black",
                    zorder=60,
                )
        # Measure the county names before positioning the percentage column.
        # This keeps long names such as Elgeyo-Marakwet clear of the values.
        name_labels = []
        value_labels = []
        for i, (name, number) in enumerate(small):
            y = 0.735 - i * 0.02
            name_labels.append(fig.text(
                0.695, y, f"{i + 1:>2}  {name}",
                fontsize=7.7, weight="bold", color="black", ha="left",
            ))
            value_labels.append(fig.text(
                0.84, y, number,
                fontsize=7.7, color="black", ha="right",
            ))
        if name_labels:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            figure_width = fig.bbox.width
            name_right = max(
                label.get_window_extent(renderer).x1 for label in name_labels
            )
            value_width = max(
                label.get_window_extent(renderer).width for label in value_labels
            )
            # A minimum 10-point gap between names and the value column.
            gap_pixels = 10 * fig.dpi / 72
            value_right = max(
                0.84, (name_right + gap_pixels + value_width - fig.bbox.x0)
                / figure_width,
            )
            for label in value_labels:
                label.set_x(value_right)



class DPICountyMapPlotter:
    """Reuse the supplied cartographic layout; save PDF only."""
    LISA_COLORS = {'High–High': '#f51c3a', 'Low–Low': '#ffc06a',
                   'High–Low': '#ff633d', 'Low–High': '#ff9249',
                   'Not significant': '#FFFFFF', 'Not assessed': '#D0D0D0'}

    def __init__(self, output_directory, dpi=300, alpha=.05):
        self.output_directory = Path(output_directory)
        self.dpi = dpi
        self.alpha = alpha

    def _save(self, figure, stem):
        path = self.output_directory / f'{stem}.pdf'
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path,
                       dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close(figure)

    def plot(self, mapped, stem, lisa=False):
        mapped = mapped.to_crs(4326).copy()
        mapped['County'] = mapped['county']
        style = _CountyMapStyle()
        figure, axis = plt.subplots(figsize=(10.5, 10.5))
        style._add_indian_ocean(axis, mapped)
        if lisa:
            labels = list(self.LISA_COLORS)
            colors = list(self.LISA_COLORS.values())
            mapped['_class'] = mapped.cluster.map(dict(zip(labels, range(len(labels)))))
            # The numbered county key retains names; cluster colour carries the result.
            mapped['_label_value'] = ''
        else:
            labels = ['0–<20%', '20–<40%', '40–<60%', '60–<80%', '80–100%']
            colors = list(style.COVARIATE_CLASS_COLORS)
            mapped['_class'] = np.minimum(np.floor(mapped.map_percent / 20), 4)
        mapped.plot(ax=axis, column='_class', cmap=ListedColormap(colors),
                    vmin=-.5, vmax=len(colors)-.5, edgecolor='0.52', linewidth=.55,
                    missing_kwds={'color': '#EEEEEE', 'hatch': '///', 'edgecolor': '0.5'}, zorder=10)
        style.COVARIATE_CLASS_COLORS = colors
        style._plot_national_outline(axis, mapped, linewidth=1.05)
        style._finish_covariate_figure(figure, axis, mapped, labels)
        if lisa:
            figure.legends[-1].set_title(f'Unadjusted p ≤ {self.alpha:g}', prop={'size': 9})
        mapped['_proportion'] = mapped.map_percent / 100
        style._annotate_covariate_values(figure, axis, mapped, '_proportion', False)
        if not lisa and mapped.map_percent.isna().any():
            axis.legend(handles=[Patch(facecolor='#EEEEEE', hatch='///', label='Unavailable / sample screen failed')],
                        loc='lower right', frameon=False, fontsize=7)
        self._save(figure, stem)


    def plot_scatter(self, local, result, stem):
        """Publication-style Moran scatterplot; colours denote quadrants.

        Quadrant membership is descriptive, independent of the LISA p-value.
        Statistics and classifications are supplied by the analysis class.
        Requires adjustText for county-label placement.
        """
        from adjustText import adjust_text
        from matplotlib.ticker import MultipleLocator, StrMethodFormatter
        from matplotlib.lines import Line2D

        z, lag = local.z.to_numpy(), local.spatial_lag.to_numpy()
        figure, axis = plt.subplots(figsize=(11, 8.2))
        figure.patch.set_facecolor('white')
        axis.set_facecolor('#FCFDFE')
        xlim = (np.floor((min(z.min(),0)-.45)*2)/2, np.ceil((max(z.max(),0)+.45)*2)/2)
        ylim = (np.floor((min(lag.min(),0)-.45)*2)/2, np.ceil((max(lag.max(),0)+.45)*2)/2)
        axis.set_xlim(*xlim)
        axis.set_ylim(*ylim)
        axis.set_aspect('equal',adjustable='box')
        axis.xaxis.set_major_locator(MultipleLocator(1))
        axis.yaxis.set_major_locator(MultipleLocator(1))
        axis.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
        axis.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
        axis.set_axisbelow(True)
        axis.grid(color='#E5E9EF',linewidth=.65)
        axis.axhline(0,color='#66758A',lw=1.1,zorder=2)
        axis.axvline(0,color='#66758A',lw=1.1,zorder=2)
        for side in ('top','right'):
            axis.spines[side].set_visible(False)
        for side in ('bottom','left'):
            axis.spines[side].set_color('#A0ACBA')
            axis.spines[side].set_linewidth(.8)
        axis.tick_params(axis='both',labelsize=11,length=4,color='#8491A3',pad=7)

        quadrants = [
            ('High–High', (z>0)&(lag>0), '#D64B4B', 'o'),
            ('Low–Low', (z<0)&(lag<0), '#27856A', 's'),
            ('High–Low', (z>0)&(lag<0), '#D48A26', '^'),
            ('Low–High', (z<0)&(lag>0), '#4878B6', 'D'),
        ]
        for label,mask,color,marker in quadrants:
            axis.scatter(z[mask],lag[mask],s=62,c=color,marker=marker,
                         edgecolors='white',linewidths=.9,zorder=4)
        neutral = (z==0)|(lag==0)
        if neutral.any():
            axis.scatter(z[neutral],lag[neutral],s=50,c='#7C8797',edgecolors='white',zorder=4)
        x = np.array(xlim)
        axis.plot(x,result.I*x,color='#263445',lw=1.7,zorder=3)
        texts = [axis.text(row.z,row.spatial_lag,row.county,fontsize=8.2,
                          color='#263445',zorder=5) for row in local.itertuples()]
        axis.set_xlabel('County value (standardised)',fontsize=12,labelpad=13,color='#263445')
        axis.set_ylabel('Spatial lag of standardised county values',fontsize=12,labelpad=13,color='#263445')
        handles = [Line2D([0],[0],marker=m,color='none',markerfacecolor=c,
                          markeredgecolor='white',markersize=8,label=name)
                   for name,_,c,m in quadrants]
        axis.legend(handles=handles,title='Scatterplot quadrants',ncol=4,
                    loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,
                    fontsize=10,title_fontsize=10,columnspacing=1.6,handletextpad=.4)
        figure.subplots_adjust(left=.13,right=.97,top=.98,bottom=.18)
        # Preserve the caller's RNG state while making label placement repeatable.
        random_state = np.random.get_state()
        try:
            np.random.seed(20261121)
            adjust_text(texts,ax=axis,expand=(1.15,1.25),force_text=(.2,.35),
                        force_pull=(.02,.02),max_move=(10,10),iter_lim=500,
                        ensure_inside_axes=True,min_arrow_len=7,
                        arrowprops=dict(arrowstyle='-',color='#9AA4B2',lw=.5))
        finally:
            np.random.set_state(random_state)
        self._save(figure,stem)

    def plot_all(self, boundaries, estimates, spatial_results):
        """Join results by county names and export maps/scatterplots as PDFs."""
        settings = spatial_results['settings']
        if settings.get('local_map_inference') != 'unadjusted':
            raise ValueError('Use the updated MoranLISAAnalyzer for unadjusted LISA maps')
        self.alpha = settings['alpha']
        global_results,local_results = spatial_results['global_moran'],spatial_results['local_moran']
        for (source,indicator), group in estimates.groupby(['source','indicator'],sort=True):
            mapped = boundaries.merge(group,on='county',validate='one_to_one')
            mapped['map_percent'] = mapped.weighted_percent.where(mapped.screen_pass)
            self.plot(mapped,Path(source)/'county_maps'/f'{indicator}__county')
            rows = global_results[global_results.source.eq(source)&global_results.indicator.eq(indicator)]
            for result in rows.itertuples():
                if result.status != 'tested':
                    continue
                local = local_results[local_results.source.eq(source)&local_results.indicator.eq(indicator)
                                      &local_results.weights.eq(result.weights)]
                lisa_map = mapped.merge(local[['county','cluster_unadjusted']].rename(columns={'cluster_unadjusted':'cluster'}),on='county',validate='one_to_one')
                self.plot(lisa_map,Path(source)/'lisa'/f'{indicator}__{result.weights}__lisa_unadjusted',lisa=True)
                self.plot_scatter(local,result,Path(source)/'moran'/f'{indicator}__{result.weights}__moran')
