"""Step 2: build the BM25 + vector indexes from SQLite. Default indexes the TRAIN split (+ open tickets) so eval stays honest."""
import argparse
import _common  # noqa
from app import db
from app.indexer import Indexer
from app.models import Embedder

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="train,open", help="ticket splits to index; use train,val,test,open for a production-style index")
a = ap.parse_args()
con = db.connect()
db.init_db(con)
emb = Embedder()
print("embedder:", emb.name)
print(Indexer(con, emb).rebuild(tuple(a.splits.split(","))))
