import asyncio
import csv
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import cv2
import geopandas as gpd
import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds
from tqdm import tqdm

# =============================================================================
# USER CONFIGURATION — edit here, then run this file in your IDE.
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR
OUTPUT_DIR = BASE_DIR / "Unreviewed"
SELECTED_COUNTIES = [
    "fairfax",
    "marietta",
    "mecklenburg",
    "marion",
    "wake",
]
WORKERS = 8              # Concurrent tile pairs per county
CPU_WORKERS = 16
TILE_PX = 3500
PARALLEL_COUNTIES = 3
MAX_DIM = 512
RETRIES = 3
SKIP_503 = True          # Stop county on service unavailable
LIMIT = 25               # 0 = all parcels; 25 = test run per county
GSD = None               # None = use county-specific resolution below
MIN_AREA = 100.0         # Projected square meters
MAX_ACRES = 0            # 0 = no maximum

# Edit parcel paths, ID columns, CRS and resolution here.
COUNTIES = [{'name': 'fairfax',
  'path': 'Fairfax County VA/parcels.parquet',
  'id': 'parcel_id',
  'epsg': 26918,
  'crs': None,
  'gsd': 0.0762,
  'raleigh_filter': False,
  'services': [{'year': 2023,
                'url': 'https://www.fairfaxcounty.gov/gisimagery/rest/services/AerialPhotography/2023AerialPhotography3inch/ImageServer'},
               {'year': 2026,
                'url': 'https://www.fairfaxcounty.gov/gisimagery/rest/services/AerialPhotography/2026AerialPhotography3inch/ImageServer'}]},
 {'name': 'snohomish',
  'path': 'Snohomish County WA/parcels.parquet',
  'id': 'parcel_id',
  'epsg': 26910,
  'crs': None,
  'gsd': 0.15,
  'raleigh_filter': False,
  'services': [{'year': 2020,
                'url': 'https://gis.snoco.org/img/rest/services/Imagery/Aerial_2020/ImageServer'},
               {'year': 2024,
                'url': 'https://gis.snoco.org/img/rest/services/Imagery/Aerial_2024/ImageServer'}]},
 {'name': 'marietta',
  'path': 'Marietta GA/parcels.parquet',
  'id': 'DLP',
  'feature_id': 'OBJECTID',
  'epsg': 26916,
  'crs': None,
  'gsd': 0.15,
  'raleigh_filter': False,
  'services': [{'year': 2020,
                'url': 'https://secure.mariettaga.gov/imageserver/rest/services/Imagery/2020_Aerial_Imagery/ImageServer'},
               {'year': 2025,
                'url': 'https://secure.mariettaga.gov/imageserver/rest/services/Imagery/2025_Aerial_Imagery/ImageServer'}]},
 {'name': 'mecklenburg',
  'path': 'Mecklenburg/School_Parcels_CMS_Parcels_py.parquet',
  'id': 'cms_pid',
  'epsg': 3857,
  'crs': 'EPSG:2264',
  'gsd': 0.15,
  'raleigh_filter': False,
  'services': [{'year': 2022,
                'url': 'https://meckaerial.mecklenburgcountync.gov/server/rest/services/aerial2022/MapServer'},
               {'year': 2025,
                'url': 'https://meckaerial.mecklenburgcountync.gov/server/rest/services/aerial2025/MapServer'}]},
 {'name': 'marion',
  'path': 'Marion County IN/Parcels_Parcels.parquet',
  'id': 'PARCEL_C',
  'feature_id': 'OBJECTID',
  'epsg': 3857,
  'crs': 'EPSG:2965',
  'gsd': 0.3,
  'raleigh_filter': False,
  'services': [{'year': 2021,
                'url': 'https://di-ingov.img.arcgis.com/arcgis/rest/services/DynamicWebMercator/Indiana_2021_Imagery/ImageServer',
                'params': {'bandIds': '0,1,2', 'pixelType': 'U8'}},
               {'year': 2025,
                'url': 'https://di-ingov.img.arcgis.com/arcgis/rest/services/DynamicWebMercator/Indiana_2025_Imagery/ImageServer',
                'params': {'bandIds': '0,1,2', 'pixelType': 'U8'}}]},
 {'name': 'wake',
  'path': 'Wake County/Property_Property.parquet',
  'id': 'PIN_NUM',
  'epsg': 3857,
  'crs': 'EPSG:2264',
  'gsd': 0.15,
  'raleigh_filter': True,
  'services': [{'year': 2023,
                'url': 'https://maps.raleighnc.gov/images/rest/services/Orthos2023/ImageServer'},
               {'year': 2025,
                'url': 'https://maps.raleighnc.gov/images/rest/services/tiled/Images2025_tiled/ImageServer'}]}]

# =============================================================================
# EXTRACTION ENGINE — no edits normally needed below this line.
# =============================================================================

cv2.setNumThreads(1)


def resolve_ids(g, c):
    raw = g[c['id']].astype('string').str.strip()
    ids = raw.str.replace(r'\.0$', '', regex=True).str.replace(r'[^A-Za-z0-9_-]', '_', regex=True)
    missing = ids.isna() | ids.eq('').fillna(False)
    repeated = ids.str.lower().duplicated(keep=False) & ~missing
    feature = c.get('feature_id')
    if feature:
        oid = g[feature].astype('string').str.strip()
        if oid.isna().any() or oid.eq('').any() or oid.duplicated().any() or not oid.str.fullmatch(r'[0-9]+').all():
            raise ValueError(f"Invalid unique feature identifier: {feature}")
        ids = ids.copy()
        ids.loc[repeated] = ids.loc[repeated] + '__oid_' + oid.loc[repeated]
        ids.loc[missing] = 'missing__oid_' + oid.loc[missing]
        keep = ~ids.isna()
    else:
        keep = ~missing
    if ids.loc[keep].str.lower().duplicated().any():
        raise ValueError('Unresolved filename collision; inspect source identifiers')
    print(f"{c['name']}: {int(missing.sum())} missing IDs, {int(repeated.sum())} repeated/colliding ID rows; {int((~keep).sum())} skipped")
    return ids, keep


def prepare(c, root, out, limit, min_area, max_acres):
    g = gpd.read_parquet(root / c['path']).reset_index(drop=True)
    ids, keep = resolve_ids(g, c)
    g = g.loc[keep].copy()
    g['_output_id'] = ids.loc[keep]
    if g.crs is None:
        if not c.get('crs'):
            raise ValueError('Missing CRS; configure crs explicitly')
        g = g.set_crs(c['crs'])
    if c.get('raleigh_filter'):
        g = g[(g.CITY == 'RAL') | (g.PLANNING_J == 'RA')]
    g = g[g.geometry.notna()].to_crs(c['epsg'])
    g.geometry = g.geometry.make_valid()
    g = g[g.geometry.geom_type.isin(['Polygon', 'MultiPolygon']) & ~g.geometry.is_empty]
    g = g[g.area >= min_area]
    if max_acres:
        g = g[g.area <= max_acres * 4046.8564224]
    ids = g['_output_id']
    rows = list(zip(ids, g.geometry))
    if limit:
        rows = rows[:limit]
    years = [s['year'] for s in c['services']]
    existing = {p.name for p in out.glob(c['name'] + '_*.png') if p.stat().st_size > 0}
    pending = [(i, geom) for i, geom in rows if not all(f"{c['name']}_{i}_{y}.png" in existing for y in years)]
    return pending, len(rows), len(rows) - len(pending)


def grid(items, res, cap):
    bins = defaultdict(list)
    for item in items:
        p = item[1].centroid
        bins[(math.floor(p.x / (res * cap * .8)), math.floor(p.y / (res * cap * .8)))].append(item)
    return list(bins.values())


def extent(items, res):
    b = np.array([g.bounds for _, g in items])
    x0, y0 = np.floor(b[:, :2].min(axis=0) / res) * res
    x1, y1 = np.ceil(b[:, 2:].max(axis=0) / res) * res
    w, h = max(1, round((x1-x0)/res)), max(1, round((y1-y0)/res))
    return (float(x0), float(y0), float(x0+w*res), float(y0+h*res)), w, h


def split(items):
    b = np.array([g.bounds for _, g in items]); centers = (b[:, :2]+b[:, 2:])/2
    axis = int(np.argmax(np.ptp(centers, axis=0)))
    ordered = [items[i] for i in np.argsort(centers[:, axis])]
    n = len(ordered)//2
    return ordered[:n], ordered[n:]


class ServiceUnavailable(RuntimeError):
    pass


def check_503(status, payload, s, args):
    error = payload.get("error", {}) if isinstance(payload, dict) else {}
    if args.skip_503 and (status == 503 or str(error.get("code")) == "503"):
        raise ServiceUnavailable(f"{s['year']} service unavailable (503): {error.get('message', s['url'])}")


async def metadata(session, s, args):
    async with session.get(s['url'], params={'f':'json'}) as r:
        check_503(r.status, {}, s, args)
        r.raise_for_status(); m = await r.json(content_type=None)
        check_503(r.status, m, s, args)
        if 'error' in m: raise RuntimeError(m['error'])
        return min(int(m.get('maxImageWidth') or 4096), int(m.get('maxImageHeight') or 4096))


async def fetch(session, s, bbox, w, h, epsg, args, stats):
    ismap = s['url'].endswith('/MapServer')
    p = dict(bbox=','.join(map(str,bbox)), bboxSR=epsg, imageSR=epsg, size=f'{w},{h}', format='png32', f='image')
    if ismap: p['transparent'] = 'false'
    else:
        p.update(adjustAspectRatio='false', interpolation='RSP_BilinearInterpolation')
        p.update(s.get('params', {}))
    url = s['url'] + ('/export' if ismap else '/exportImage')
    for attempt in range(args.retries+1):
        delay = 0
        try:
            stats['requests'] += 1
            async with session.get(url, params=p) as r:
                check_503(r.status, {}, s, args)
                if r.status in (429, 503):
                    try: delay = float(r.headers.get('Retry-After', 0))
                    except ValueError: pass
                r.raise_for_status()
                raw = await r.read()
                if 'image' not in r.headers.get('Content-Type','').lower():
                    try: payload = json.loads(raw)
                    except (ValueError, UnicodeError): payload = {}
                    check_503(r.status, payload, s, args)
                    raise ValueError(f'Non-image response: {raw[:200]!r}')
                stats['bytes'] += len(raw)
                return raw
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            if attempt == args.retries: raise
            stats['retries'] += 1
            await asyncio.sleep(max(delay, min(30, 2**attempt)+random.random()))


def extract(raws, bbox, w, h, items, c, out, max_dim):
    arrays = []
    for raw in raws:
        a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if a is None or a.shape[:2] != (h,w) or a.ndim != 3 or a.shape[2] not in (3,4) or a.dtype != np.uint8:
            raise ValueError('Unexpected image dimensions, channels or dtype')
        arrays.append(a)
    x0,y0,x1,y1 = bbox; dx=(x1-x0)/w; dy=(y1-y0)/h
    failed=[]; saved=0
    for pid, geom in items:
        try:
            a,b,d,e = geom.bounds
            l=max(0,math.floor((a-x0)/dx)); r=min(w,math.ceil((d-x0)/dx))
            t=max(0,math.floor((y1-e)/dy)); bot=min(h,math.ceil((y1-b)/dy))
            if r<=l or bot<=t: raise ValueError('Empty crop')
            transform=from_bounds(x0+l*dx,y1-bot*dy,x0+r*dx,y1-t*dy,r-l,bot-t)
            mask=geometry_mask([geom],out_shape=(bot-t,r-l),transform=transform,invert=True,all_touched=True)
            if not mask.any(): raise ValueError('Empty mask')
            outputs=[]
            for arr in arrays:
                crop=arr[t:bot,l:r]; rgb=crop[:,:,:3].copy()
                if crop.shape[2]==4 and (crop[:,:,3][mask]==255).mean()<.95: raise ValueError('Insufficient alpha coverage')
                pix=rgb[mask]
                if pix.mean()<5 or pix.mean()>250 or pix.std()<3: raise ValueError('Blank or low variance imagery')
                rgb[~mask]=0
                if max(rgb.shape[:2])>max_dim:
                    scale=max_dim/max(rgb.shape[:2]); size=(max(1,round(rgb.shape[1]*scale)),max(1,round(rgb.shape[0]*scale)))
                    rgb=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
                    m=cv2.resize(mask.astype('uint8'),size,interpolation=cv2.INTER_NEAREST).astype(bool); rgb[~m]=0
                outputs.append(rgb)
            paths=[out/f"{c['name']}_{pid}_{s['year']}.png" for s in c['services']]
            for path,img in zip(paths,outputs):
                ok, encoded=cv2.imencode('.png',img,[cv2.IMWRITE_PNG_COMPRESSION,1])
                if not ok: raise IOError('PNG encoding failed')
                tmp=path.with_suffix('.tmp'); tmp.write_bytes(encoded.tobytes()); os.replace(tmp,path)
            saved+=1
        except Exception as exc: failed.append((pid,str(exc)))
    return saved,failed


async def run_county(c,args,session,pool,pos):
    start=time.perf_counter(); loop=asyncio.get_running_loop()
    items,selected,skipped=await loop.run_in_executor(pool,prepare,c,args.root,args.output,args.limit,args.min_area,args.max_acres)
    tqdm.write(f"{c['name']}: selected={selected}, existing={skipped}, pending={len(items)}")
    if not items:
        status = "all selected pairs already exist" if selected else "no eligible parcels"
        tqdm.write(f"{c['name']}: selected={selected}, existing={skipped}, saved=0, failed=0; {status}")
        return 0
    def write_failures(rows):
        with (args.output/f"{c['name']}_failures.csv").open('w',newline='',encoding='utf8') as f:
            writer=csv.writer(f); writer.writerow(['parcel_id','error']); writer.writerows(rows)
    caps=await asyncio.gather(*(metadata(session,s,args) for s in c['services']),return_exceptions=True)
    unavailable=next((x for x in caps if isinstance(x,ServiceUnavailable)),None)
    if unavailable:
        write_failures((p,str(unavailable)) for p,_ in items)
        tqdm.write(f"{c['name']}: selected={selected}, existing={skipped}, saved=0, deferred={len(items)}; {unavailable}")
        return len(items)
    for result in caps:
        if isinstance(result,Exception): raise result
    cap=min(args.tile_px,*caps); res=args.gsd or c['gsd']
    groups=grid(items,res,cap); stats=dict(requests=0,bytes=0,retries=0); saved=0; failures=[]
    unavailable = None
    async def process(group):
        nonlocal saved, unavailable
        if unavailable:
            failures.extend((p,str(unavailable)) for p,_ in group); bar.update(len(group)); return
        bbox,w,h=extent(group,res)
        if max(w,h)>cap and len(group)>1:
            for part in split(group): await process(part)
            return
        if max(w,h)>cap:
            bbox,w,h=extent(group,res*math.ceil(max(w,h)/cap))
        try:
            results=await asyncio.gather(*(fetch(session,s,bbox,w,h,c['epsg'],args,stats) for s in c['services']),return_exceptions=True)
            for result in results:
                if isinstance(result,ServiceUnavailable): raise result
            for result in results:
                if isinstance(result,Exception): raise result
            n,errors=await loop.run_in_executor(pool,extract,results,bbox,w,h,group,c,args.output,args.max_dim)
            saved+=n
            # Retry failed crops individually, avoiding a full batch re-download.
            if errors and len(group)>1:
                bad={p for p,_ in errors}
                for item in group:
                    if item[0] in bad: await process([item])
                bar.update(n)
            else:
                failures.extend(errors); bar.update(len(group))
        except ServiceUnavailable as exc:
            unavailable = exc
            failures.extend((p,str(exc)) for p,_ in group); bar.update(len(group))
        except Exception as exc:
            if len(group)>1 and not isinstance(exc,(aiohttp.ClientError,asyncio.TimeoutError)):
                for part in split(group): await process(part)
            else:
                failures.extend((p,str(exc)) for p,_ in group); bar.update(len(group))
        bar.set_postfix(saved=saved,failed=len(failures),req=stats['requests'],refresh=False)
    iterator=iter(groups)
    async def worker():
        for group in iterator: await process(group)
    with tqdm(total=len(items),desc=c['name'],position=pos,unit='pair') as bar:
        await asyncio.gather(*(worker() for _ in range(args.workers)))
    write_failures(failures)
    if unavailable: tqdm.write(f"{c['name']}: stopped new requests; {unavailable}")
    elapsed=time.perf_counter()-start
    tqdm.write(f"{c['name']}: selected={selected}, existing={skipped}, saved={saved}, failed={len(failures)}, {saved/max(elapsed,.001):.2f} pairs/s, {stats}, {elapsed:.1f}s")
    return len(failures)


async def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    configs=COUNTIES
    if args.county: configs=[c for c in configs if c['name'] in args.county]
    if not configs: raise ValueError('No matching counties')
    # County waves bound the number of decoded tiles and open connections.
    failures=0
    with ThreadPoolExecutor(max_workers=args.cpu_workers) as pool:
        connector=aiohttp.TCPConnector(limit=args.workers*2*args.parallel_counties,limit_per_host=args.workers*2,ttl_dns_cache=600)
        async with aiohttp.ClientSession(connector=connector,timeout=aiohttp.ClientTimeout(total=120,connect=15),headers={'User-Agent':'ParcelImagery/1.0'}) as session:
            for i in range(0,len(configs),args.parallel_counties):
                results=await asyncio.gather(*(run_county(c,args,session,pool,j) for j,c in enumerate(configs[i:i+args.parallel_counties])),return_exceptions=True)
                for c,r in zip(configs[i:i+args.parallel_counties],results):
                    if isinstance(r,Exception): print(c['name'],repr(r)); failures+=1
                    else: failures+=r
    return bool(failures)


if __name__ == '__main__':
    args = SimpleNamespace(
        root=Path(DATA_ROOT), output=Path(OUTPUT_DIR), county=SELECTED_COUNTIES,
        workers=WORKERS, cpu_workers=CPU_WORKERS, parallel_counties=PARALLEL_COUNTIES,
        tile_px=TILE_PX, max_dim=MAX_DIM, retries=RETRIES, skip_503=SKIP_503, limit=LIMIT,
        gsd=GSD, min_area=MIN_AREA, max_acres=MAX_ACRES,
    )
    if min(WORKERS, CPU_WORKERS, PARALLEL_COUNTIES, TILE_PX, MAX_DIM) < 1:
        raise ValueError('Worker counts and dimensions must be positive')
    if min(RETRIES, LIMIT, MIN_AREA, MAX_ACRES) < 0 or (GSD is not None and GSD <= 0):
        raise ValueError('Invalid retry, limit, area or GSD setting')
    raise SystemExit(asyncio.run(main(args)))
