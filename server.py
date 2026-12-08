"""Interactive NeuralPARC viewer. Run: python server.py, then open the URL."""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from shapely.geometry import MultiPolygon, Polygon

from setup_problem import default_scene, load

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
PARC, _ = load()
LOCK = threading.Lock()  # NeuralPARC caches are not thread-safe
MAX_AUTO_PLANS = 6


def polys_to_json(geom):
    if geom.is_empty:
        return []
    geoms = geom.geoms if hasattr(geom, 'geoms') else [geom]
    out = []
    for g in geoms:
        if isinstance(g, Polygon) and not g.is_empty:
            out.append([list(g.exterior.coords)] +
                       [list(h.coords) for h in g.interiors])
    return out


def plan_json(plan):
    if plan is None:
        return None
    return {'k': plan['k'].tolist(), 'traj': plan['traj'].tolist(),
            'heading': plan['heading'], 'region': plan['region']}


def compute(body):
    obstacles, goal = body['obstacles'], body['goal']
    h_lo, h_hi = body.get('heading', default_scene()[2:])
    with LOCK:
        t = time.perf_counter()
        res = PARC.compute(obstacles, goal, h_lo, h_hi)
        # A few certified example plans, one per safe component
        safe = res['safe']
        comps = sorted(safe.geoms if hasattr(safe, 'geoms') else
                       ([safe] if not safe.is_empty else []),
                       key=lambda g: -g.area)[:MAX_AUTO_PLANS]
        plans = [plan_json(PARC.plan(np.array(c.representative_point().coords[0])))
                 for c in comps]
        total = 1e3 * (time.perf_counter() - t)
    return {'safe': polys_to_json(safe), 'brs': polys_to_json(res['brs']),
            'plans': [p for p in plans if p], 'safe_area': safe.area,
            'n_regions': res['n_regions'],
            'n_reach_regions': res['n_reach_regions'],
            'timing_ms': {**res['timing_ms'], 'total': total}}


def plan(body):
    with LOCK:
        return {'plan': plan_json(PARC.plan(np.asarray(body['p0'], float)))}


def scene(_):
    obstacles, goal, h_lo, h_hi = default_scene()
    car = PARC.car_poly.tolist()
    return {'obstacles': obstacles, 'goal': goal, 'heading': [h_lo, h_hi],
            'car_poly': car}


ROUTES = {'/api/compute': compute, '/api/plan': plan, '/api/scene': scene}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ROUTES:
            return self._send(200, json.dumps(ROUTES[self.path](None)).encode(),
                              'application/json')
        path = 'index.html' if self.path in ('/', '') else self.path.lstrip('/')
        full = os.path.normpath(os.path.join(STATIC, path))
        if not full.startswith(STATIC) or not os.path.isfile(full):
            return self._send(404, b'not found', 'text/plain')
        with open(full, 'rb') as f:
            self._send(200, f.read(), 'text/html; charset=utf-8')

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if fn is None:
            return self._send(404, b'not found', 'text/plain')
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        try:
            out = fn(body)
        except Exception as e:  # surface errors in the UI instead of hanging
            return self._send(500, json.dumps({'error': repr(e)}).encode(),
                              'application/json')
        self._send(200, json.dumps(out).encode(), 'application/json')


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f'NeuralPARC viewer: http://localhost:{port}')
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
