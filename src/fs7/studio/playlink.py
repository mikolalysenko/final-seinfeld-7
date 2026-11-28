"""Play from the studio (T123): /play/ is the play page (fs7.play) of the
studio's own play worker, the one the Combat tab uses (fs7.studio.combat
Player: `fs7 play` on a local port, started on the first visit, stopped
after 10 minutes without a viewer). So a link from any tab, such as

    /play/?build=main&scene=warp:MD1_1          a map (Maps, Dialog)
    /play/?scene=movie:EARITHDD                 a few seconds before a movie (Movies)
    /play/?scene=warp:MDS7&leader=tifa          a party model walking its map (Models)
    /play/?build=task-T123                      a build (Builds)

plays it without the tailnet play server (:8470) running. The page asks
before replacing a game someone is already playing in that worker.
"""

from __future__ import annotations

from aiohttp import web

from .combat import COMBAT_KEY


def add_routes(app: web.Application, S) -> None:
    async def play(request):
        combat = request.app[COMBAT_KEY]
        player = combat["player"]
        if not player.running or player.ws is None or player.ws.closed:
            await player.ensure()
        tail = request.match_info.get("tail", "")
        if request.method != "GET":          # the page's POSTs (prepare all scenes)
            if ".." in tail.split("/"):
                raise web.HTTPBadRequest()
            async with player.http.request(request.method, f"http://127.0.0.1:{player.port}/{tail}",
                                           data=await request.read(),
                                           headers={"Content-Type": request.headers.get("Content-Type", "application/json")}) as r:
                return web.Response(body=await r.read(), status=r.status,
                                    headers={"Content-Type": r.headers.get("Content-Type", "application/json")})
        return await combat["proxy"](request)

    async def bare(request):
        raise web.HTTPFound("/play/" + (f"?{request.query_string}" if request.query_string else ""))

    app.router.add_get("/play", bare)
    app.router.add_route("*", "/play/{tail:.*}", play)
