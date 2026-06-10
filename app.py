from fastapi import FastAPI, UploadFile, File
import numpy as np
import cv2
import tempfile
import os

from src.puzzle_core import process_images

app = FastAPI()

@app.post("/match")
async def match_puzzle(files: list[UploadFile] = File(...)):
    paths = []

    # 保存上传文件
    for f in files:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        content = await f.read()
        tmp.write(content)
        tmp.close()
        paths.append(tmp.name)

    # 核心处理
    result = process_images(paths)

    # 清理临时文件
    for p in paths:
        os.remove(p)

    return result