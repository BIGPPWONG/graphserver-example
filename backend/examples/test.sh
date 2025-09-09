#!/bin/bash

curl -X POST http://localhost:9597/research \
     -H "Content-Type: application/json" \
     -d '{"query":"北京旅游攻略"}'