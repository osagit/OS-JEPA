"""Système 2 : carte cognitive épisodique (graphe de sous-buts), reconstruite à chaque épisode.

Les nœuds sont les positions de « moi » estimées dans le latent ; aucune carte n'est donnée.
"""

from collections import deque


class EpisodicSubgoalGraph:
    def __init__(self, H, W):
        self.H, self.W = H, W
        self.visited, self.blocked, self.pred_blocked, self.tried_salient = set(), set(), set(), set()

    def in_bounds(self, p):
        return 0 <= p[0] < self.H and 0 <= p[1] < self.W

    def neighbors(self, p):
        x, y = p
        for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if self.in_bounds(q):
                yield q

    def mark_visited(self, p):
        self.visited.add(p)
        self.blocked.discard(p)
        self.pred_blocked.discard(p)

    def mark_pred_blocked(self, p):
        if p not in self.visited:
            self.pred_blocked.add(p)

    def mark_blocked(self, p):
        if p not in self.visited:
            self.blocked.add(p)

    def on_world_changed(self, p):
        """Une interaction a modifié le latent en p : on rouvre p et on réautorise les objets saillants."""
        self.blocked.discard(p)
        self.pred_blocked.discard(p)
        self.tried_salient.clear()

    def bfs_next_step(self, start, targets):
        """(premier pas, cible atteinte, distance) ; ne traverse que des cases visitées non bloquées."""
        if start in targets:
            return start, start, 0
        q, seen = deque([(start, None, 0)]), {start}
        while q:
            cur, hop, dist = q.popleft()
            for nb in self.neighbors(cur):
                if nb in seen:
                    continue
                if nb in targets:
                    return (nb if hop is None else hop), nb, dist + 1
                if nb in self.visited and nb not in self.blocked:
                    seen.add(nb)
                    q.append((nb, nb if hop is None else hop, dist + 1))
        return None, None, 9999

    def choose_subgoal(self, start, salient, front_pos=None):
        """Prochain sous-but (case voisine) pour S1, et la cible lointaine qui le motive."""
        active = [p for p in salient if p not in self.tried_salient and p not in self.visited]

        # 1) Objet saillant atteignable : y aller (s'il est bloquant, viser une case visitée adjacente).
        reach = []
        for sp in active:
            if sp in self.blocked:
                adj = {nb for nb in self.neighbors(sp) if nb in self.visited}
                if start in adj:
                    return sp, sp
                if adj:
                    hop, _, d = self.bfs_next_step(start, adj)
                    if hop is not None:
                        reach.append((d, hop, sp))
            else:
                hop, _, d = self.bfs_next_step(start, {sp})
                if hop is not None:
                    reach.append((d, hop, sp))
        if reach:
            reach.sort(key=lambda x: x[0])
            return reach[0][1], reach[0][2]

        # 2) Sinon : frontière d'exploration, guidée par la distance aux objets saillants.
        frontiers = {nb for v in self.visited for nb in self.neighbors(v) if nb not in self.visited and nb not in self.blocked}
        if not frontiers:
            return None, None
        ref = active if active else salient
        best = None
        for f in sorted(frontiers):
            hop, _, d_graph = self.bfs_next_step(start, {f})
            if hop is None:
                continue
            h = min(abs(f[0] - t[0]) + abs(f[1] - t[1]) for t in ref) if ref else 0
            score = d_graph + 1.5 * h + (20.0 if f in self.pred_blocked else 0.0) - (0.05 if hop == front_pos else 0.0)
            if best is None or score < best[0]:
                best = (score, hop, f)
        return (best[1], best[2]) if best else (None, None)
