#!/usr/bin/env python
"""
Copy arrays and groups between Zarr stores as they are stored (chunks are not decoded nor
recompressed), together with the metadata of the root group (attributes of the scan), so that the
output store opens as a group by itself. Nodes of the same name in the output are replaced.

Stores: *.zip, *.zar zip stores (written by denpy.ZARZS, nodes can be replaced), other paths
directory stores.

Example: keep the median dark and the parameters next to the cleaned projections

	copyZarrNodes origin/raw.zar clean.zar dar_median params

Created: 11/2026

@author: Vojtech Kulvait
@license: GNU GPL v3
"""

import argparse
import asyncio
import logging
import sys
import zarr
from zarr.core.buffer import default_buffer_prototype
from denpy import ZARZS

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
ch.setFormatter(logging.Formatter('%(asctime)s - %(name)s:%(lineno)d - %(levelname)s : %(message)s', datefmt='%d.%m.%Y %H:%M:%S'))
log.addHandler(ch)
log.propagate = False

ROOT_METADATA_KEYS = ("zarr.json", ".zgroup", ".zattrs")  # zarr v3, v2


def openStore(path, write):
	if path.endswith(".zip") or path.endswith(".zar"):
		if not write:
			return ZARZS.ZipStore(path, mode="r")
		store = ZARZS.ZipStore(path, mode="a")
		store._sync_open()  # After this fix might be removed https://github.com/zarr-developers/zarr-python/issues/3846
		return store
	return zarr.storage.LocalStore(path, read_only=not write)


async def copyNodes(source, target, nodes, batch=64):
	prototype = default_buffer_prototype()
	async def copyKeys(keys):
		for i in range(0, len(keys), batch):
			values = await asyncio.gather(*(source.get(k, prototype) for k in keys[i:i + batch]))
			await asyncio.gather(*(target.set(k, v) for k, v in zip(keys[i:i + batch], values)))
	root = [k for k in ROOT_METADATA_KEYS if await source.exists(k)]
	if not root:
		raise ValueError("Source store has no root group metadata")
	await copyKeys(root)
	log.info("Copied root group metadata %s"%(root,))
	for node in nodes:
		prefix = node.strip("/") + "/"
		keys = [k async for k in source.list_prefix(prefix)]
		if not keys:
			raise ValueError(f"No array or group '{node}' in the source store")
		await target.delete_dir(prefix.rstrip("/"))  # stale chunks of a replaced node
		await copyKeys(keys)
		log.info("Copied '%s', %d keys"%(node, len(keys)))


def main():
	parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter, description=__doc__.split("\n\n")[0].strip())
	parser.add_argument("input", help="Source Zarr store.")
	parser.add_argument("output", help="Target Zarr store, created if missing.")
	parser.add_argument("nodes", nargs="*", help="Arrays or groups to copy (paths in the store); only the root group metadata without any.")
	ARG = parser.parse_args()
	log.info("START copyZarrNodes %s"%(" ".join(sys.argv[1:]),))
	source = openStore(ARG.input, write=False)
	target = openStore(ARG.output, write=True)
	try:
		asyncio.run(copyNodes(source, target, ARG.nodes))
	finally:
		target.close()
		source.close()
	log.info("END copyZarrNodes")
	return 0

if __name__ == "__main__":
	sys.exit(main())
