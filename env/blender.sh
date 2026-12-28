#!/usr/bin/env bash
# スクリプトが呼び出すBlender。PATHにないときは BLENDER=/場所/blender を付けて実行する
exec "${BLENDER:-blender}" "$@"
