"""Consultas somente leitura. Validar a revisão antes e depois de cada leitura."""
from collections import Counter, OrderedDict
import json
from threading import Lock, Semaphore
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from .analytics import Commands, summarize
from .catalog import SESSION_ID, lookup
from .management import TERMINAL
from .replay import index
from .replay_api import resolve, ERRORS
from .timeline import timeline


class Cache:
    def __init__(self, maximum=64*1024**2):
        self.maximum = maximum
        self.items = OrderedDict()
        self.lock = Lock()
        self.size = 0

    def get(self,key,compute):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        result=json.dumps(compute(),allow_nan=False,separators=(",",":")).encode()
        with self.lock:
            if key not in self.items and len(result)<=self.maximum:
                self.items[key]=result
                self.size+=len(result)
                while self.size>self.maximum or len(self.items)>128:
                    self.size-=len(self.items.popitem(last=False)[1])
        return result


def options(population: Literal["all","candidates","eligible"]="all",
            weighting: Literal["frame","time"]="frame",
            center: float=Query(.05,ge=0,le=.25),
            saturation: float=Query(.025,ge=0,le=.20)):
    return population,weighting,center,saturation


def router(storage):
    api=APIRouter(prefix="/api/v1")
    cache=Cache()
    workers=Semaphore(2)

    def checked(key,versions,build):
        try:
            with workers:
                raw=cache.get(key,build)
                for name,rev in versions:
                    resolve(storage,name,rev)
            return Response(raw,media_type="application/json")
        except ERRORS:
            raise HTTPException(409,"Dados incompletos ou incompatíveis. Atualize a consulta.")

    @api.get("/sessions/{name}/timeline")
    def chart(name:str,revision:str,start:int=Query(ge=0),end:int=Query(ge=0),
              width:int=Query(800,ge=1,le=2048)):
        paths,rev=resolve(storage,name,revision)
        return checked(("timeline",rev,start,end,width),[(name,rev)],
                       lambda: timeline(paths,rev,index(paths,rev)[0],start,end,width))

    def analyze(names,config,section=None):
        storage.check_roots()
        paths={}
        unavailable=[]
        overview_query = names is None
        if overview_query:
            names=sorted(p.name for p in storage.root.iterdir()
                         if SESSION_ID.fullmatch(p.name) and not p.is_symlink() and p.is_dir() and (p/"metadata.json").is_file())
        for name in dict.fromkeys(names):
            try:
                paths[name]=resolve(storage,name)
            except HTTPException as error:
                if not overview_query:
                    raise
                if error.status_code != 409:
                    unavailable.append(name)
        versions=tuple((name,rev) for name,(_,rev) in paths.items())

        def build():
            combined=Commands()
            sessions=[]
            errors=unavailable.copy()
            for name,(path,rev) in paths.items():
                detail=lookup(storage.root,name)
                if detail and "validation_unavailable" in detail.rejection_reasons:
                    raise HTTPException(409, "Validação indisponível. Tente novamente.")
                if not detail or detail.session_status not in TERMINAL:
                    raise HTTPException(409,"Sessão alterada")
                try:
                    stats,entry=summarize(path,rev,detail,*config)
                except ERRORS:
                    if section:
                        raise
                    errors.append(name)
                    continue
                if section:
                    return entry if section=="analytics" else entry["cadence"]
                combined.merge(stats)
                sessions.append(entry)
            totals={k:sum(s[k] for s in sessions) for k in
                    ("frames","valid","excluded","candidates","eligible_frames")}
            totals["duration"]=sum(s["duration"] for s in sessions if s["duration"] is not None)
            totals["unknown_duration"]=sum(s["duration"] is None for s in sessions)
            for k in ("technical","review","eligible"):
                totals[k]=Counter(str(s[k]) for s in sessions)
            return dict(totals=totals,sessions=sessions,errors=errors,stats=combined.summary())

        return checked((section,versions,config,tuple(unavailable)),versions,build)

    @api.get("/sessions/{name}/analytics")
    def individual(name:str,config=Depends(options)):
        return analyze([name],config,"analytics")

    @api.get("/sessions/{name}/cadence")
    def cadence(name:str):
        return analyze([name],("all","frame",.05,.025),"cadence")

    @api.get("/analytics/overview")
    def overview(config=Depends(options)):
        return analyze(None,config)

    @api.get("/analytics/compare")
    def compare(ids:list[str]=Query(min_length=1,max_length=100),config=Depends(options)):
        return analyze(ids,config)

    return api
