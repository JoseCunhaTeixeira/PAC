#!/bin/sh
set -e

refuse() {
    echo "PAC does not start: $*" >&2
    exit 1
}

# Whether data/records holds nothing but a .gitkeep: the seed below then fills it.
records_empty() {
    [ -z "$(ls -A data/records 2> /dev/null | grep -vx '\.gitkeep')" ]
}

# The folders of a PAC before data/records and data/processing, mounted by an older compose
# file: what PAC wrote would stay inside the container, lost with it.
for old in input output; do
    if [ -e "data/$old" ]; then
        refuse "data/$old is mounted, as an older docker compose file mounts it, and what PAC" \
            "wrote inside the container would be lost with it; move to PAC's new folders as the" \
            "README's \"Moving to PAC's new folder names (once)\" says, then start PAC again."
    fi
done

# PAC's data folders, made where they are missing (nothing mounted there), each writable by
# PAC's user, as Docker makes a folder it mounts where it is missing, as root; data/records only
# where it is empty, the seed then writing it: PAC only reads it, which may be mounted read-only.
for folder in records processing modeling settings silex_models; do
    mkdir -p "data/$folder" 2> /dev/null || true
    if [ ! -w "data/$folder" ] && { [ "$folder" != records ] || records_empty; }; then
        refuse "data/$folder is not writable by PAC's user (uid $(id -u)), as when Docker made" \
            "it, as root, where it was missing; make it yourself (in PAC's folder: rmdir" \
            "data/$folder && mkdir data/$folder), then start PAC again."
    fi
done

# If the bind-mounted data/records is empty (e.g. a freshly `mkdir -p`'d host
# folder for a no-clone run), seed it with the image's baked-in test
# profiles, field records, so a first run has something to try immediately.
# A folder that already has content (your own data, or a clone's committed
# test profiles) is left untouched. Nothing is seeded in the others.
if records_empty; then
    cp -r data_demo_records/. data/records/
fi

exec "$@"
