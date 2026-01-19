#!/bin/bash
# federated_learning_orchestrator.sh

# Configuration
NODES=("ubtworker1" "ubtworker2" "ubtworker3" "ubtworker4")
CLIENTS=(0 1 2 3)
OGB_PATH="$HOME/OGB/mol"
SPLIT_SOURCE="./federated_splits/ogbg-molbbbp_iid"
SPLIT_TARGET="my_ogb_data/ogbg_molbbbp/split/scaffold"

echo "=== Federated Learning Orchestrator ==="
echo "Master node: $(hostname)"

# Step 1: Run data split
echo "1. Running data split..."
cd $OGB_PATH
python split_ogb_federated.py
if [ $? -ne 0 ]; then echo "Error: Data split failed!"; exit 1; fi
echo "Split finished."

# Step 2: Distribute split files
echo "2. Distributing split files..."
for i in {0..3}; do
    node=${NODES[$i]}
    client_id=${CLIENTS[$i]}
    echo "  To $node (client_$client_id)..."
    
    # Send split file
    scp $SPLIT_SOURCE/client_$client_id/train.csv.gz \
        chenqingen@$node:$OGB_PATH/$SPLIT_TARGET/train.csv.gz
    
   # # Send global files
   # scp $SPLIT_SOURCE/global_valid.csv.gz chenqingen@$node:$OGB_PATH/$SPLIT_TARGET/
   # scp $SPLIT_SOURCE/global_test.csv.gz chenqingen@$node:$OGB_PATH/$SPLIT_TARGET/
done
echo "Distribution completed."

# Step 3: Train on nodes
echo "3. Training on nodes..."
for round in {1..50..5}; do
    pids=()
    for i in {0..3}; do
        node=${NODES[$i]}
        client_id=${CLIENTS[$i]}
        if [ $round -gt 1 ];then
            scp $OGB_PATH/global_model.pt \
            chenqingen@$node:$OGB_PATH/global_model.pt
        fi
        ssh chenqingen@$node "cd $OGB_PATH && ~/.pyenv/shims/python main_slaves.py --client_id=$client_id --fed_round=$round --filename=${node}_round_${round}.pt" &
        pids+=($!)
        echo "  Started on $node (PID: ${pids[$i]})"
    done

    echo "Waiting for training..."
    for i in {0..3}; do
        wait ${pids[$i]}
        if [ $? -eq 0 ]; then echo "  $node training done."; fi
    done

    # Step 4: Retrieve models
    echo "4. Retrieving models..."
    for i in {0..3}; do
        node=${NODES[$i]}
        client_id=${CLIENTS[$i]}
        scp chenqingen@$node:$OGB_PATH/client_${client_id}_model.pt $OGB_PATH/
        if [ -f "$OGB_PATH/client_${client_id}_model.pt" ]; then
            echo "  Model from $node retrieved."
        fi
        scp chenqingen@$node:$OGB_PATH/${node}_round_${round}.pt $OGB_PATH/result/
        if [ -f "$OGB_PATH/result/${node}_round_${round}.pt" ]; then
            echo "  result from $node retrieved."
        fi
    done

    # Step 5: Aggregate
    echo "5. Aggregating models..."
    cd $OGB_PATH
    python main_central_aggre.py --filename=result/fed_round_${round}.pt
    if [ $? -eq 0 ]; then
        echo "=== Federated Learning Completed ==="
    else
        echo "Error: Aggregation failed!"
        exit 1
    fi
done
echo "every thing done!"
