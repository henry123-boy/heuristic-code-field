#!/bin/bash
# Arguments are the kit directory, a frozen replay study and the dataset path.
set -euo pipefail
KIT=$(cd "$1" && pwd)
DATA=$(cd "$3" && pwd)
cd "$2"
python -Bu run.py verify
if [ ! -s test-lock.json ];then
 python -Bu "$KIT/scripts/stage.py" . "$DATA" val
 python -Bu -c 'import finalize,run;finalize.evaluate_all(run.frozen(),"val",3)'
 python -Bu run.py lock
fi
python -Bu "$KIT/scripts/stage.py" . "$DATA" test
python -Bu -c 'import finalize,run;models=run.frozen();run.verify_lock(models);finalize.evaluate_all(models,"test",3)'
python -Bu run.py report --test
echo CP_EVAL_DONE
