# nohup bash launch_rag_server.sh > launch_rag_server_8000.log 2>&1 &

# default empty
init_gpus=""
final_gpus=""

while getopts "i:f:" opt; do
    case $opt in
        i)
            init_gpus="$OPTARG"
        ;;
        f)
            final_gpus="$OPTARG"
        ;;
        *)
    echo "Usage: $0 -i <init_gpus> -f <final_gpus>"
    exit 1
    ;;
    esac
done


echo "Init gpus: $init_gpus"
echo "Final_gpus: $final_gpus"


port=8000

file_path=<path-to-retrieval>
index_file=$file_path/e5_Flat.index
corpus_file=$file_path/data00/jiajie_jin/flashrag_indexes/wiki_dpr_100w/wiki_dump.jsonl
retriever_name=e5
retriever_path=intfloat/e5-base-v2

echo "running on ip address:"
echo $(hostname -I | awk '{print $1}')

python wiki_server/wiki_rag_server.py --index_path $index_file \
                                            --corpus_path $corpus_file \
                                            --topk 3 \
                                            --retriever_name $retriever_name \
                                            --retriever_model $retriever_path \
                                            --faiss_gpu \
                                            --port $port \
                                            --init_gpus $init_gpus \
                                            --final_gpus $final_gpus \
