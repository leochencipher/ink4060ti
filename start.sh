#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
MODEL_NAME="ink4060-12g-tight.ik4060"

EXE=""
for candidate in \
    "$APP_DIR/ink4060" \
    "$APP_DIR/ink4060_server" \
    "$APP_DIR/build/ink4060_server" \
    "$APP_DIR/build/Release/ink4060_server"; do
    if [[ -f "$candidate" ]]; then
        EXE="$candidate"
        break
    fi
done

if [[ -z "$EXE" ]]; then
    echo "error: cannot find the ink4060 server binary in $APP_DIR" >&2
    echo "       build it first with scripts/build_linux.sh" >&2
    exit 1
fi

MODEL_PATH=""
for candidate in "$APP_DIR/$MODEL_NAME" "$APP_DIR/weights/$MODEL_NAME"; do
    if [[ -f "$candidate" ]]; then
        MODEL_PATH="$candidate"
        break
    fi
done

if [[ -z "$MODEL_PATH" ]]; then
    MODEL_PATH="$APP_DIR/$MODEL_NAME"
    PART_PATH="$MODEL_PATH.part"

    if ! command -v curl >/dev/null 2>&1; then
        echo "error: curl is required to download $MODEL_NAME." >&2
        echo "       Install it with your package manager (e.g. sudo apt install curl)." >&2
        exit 1
    fi

    REPO="${INK4060_HF_REPO:-nolimit/Inkling-2-Mini-Unbound-nv4060ti}"
    PRIMARY_URL="${INK4060_PRIMARY_URL:-https://huggingface.co/$REPO/resolve/main/$MODEL_NAME}"
    FALLBACK_URL="${INK4060_FALLBACK_URL:-https://hf-mirror.com/$REPO/resolve/main/$MODEL_NAME}"

    measure() {
        local out code time
        out="$(curl -sS -L --range 0-0 --connect-timeout 4 --max-time 6 \
            -o /dev/null -w '%{http_code} %{time_total}' "$1" 2>/dev/null || true)"
        code="${out%% *}"
        time="${out##* }"
        if [[ "$code" == "200" || "$code" == "206" ]] && [[ "$time" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
            printf '%s\n' "$time"
        fi
    }

    T_PRIMARY="$(measure "$PRIMARY_URL")"
    T_FALLBACK="$(measure "$FALLBACK_URL")"
    T_PRIMARY="${T_PRIMARY:-999}"
    T_FALLBACK="${T_FALLBACK:-999}"

    FIRST_URL="$PRIMARY_URL"
    SECOND_URL="$FALLBACK_URL"
    FIRST_NAME="primary"
    SECOND_NAME="fallback"
    if awk -v a="$T_FALLBACK" -v b="$T_PRIMARY" 'BEGIN { exit !(a < b) }'; then
        FIRST_URL="$FALLBACK_URL"
        SECOND_URL="$PRIMARY_URL"
        FIRST_NAME="fallback"
        SECOND_NAME="primary"
    fi

    echo "Mirror probe: primary=${T_PRIMARY}s fallback=${T_FALLBACK}s -> using $FIRST_NAME"
    echo "Downloading $MODEL_NAME to $PART_PATH"

    if ! curl -L -C - --fail --retry 2 --retry-delay 2 --connect-timeout 15 \
        -o "$PART_PATH" "$FIRST_URL"; then
        echo "$FIRST_NAME mirror failed, resuming from $SECOND_NAME" >&2
        if ! curl -L -C - --fail --retry 2 --retry-delay 2 --connect-timeout 15 \
            -o "$PART_PATH" "$SECOND_URL"; then
            echo "error: model download failed. Check your network and rerun start.sh;" >&2
            echo "       $PART_PATH is kept and will resume." >&2
            exit 1
        fi
    fi

    EXPECT_SHA="${INK4060_MODEL_SHA256:-}"
    if [[ -z "$EXPECT_SHA" && -f "$APP_DIR/SHA256SUMS.txt" ]]; then
        EXPECT_SHA="$(awk -v name="$MODEL_NAME" '
            { n = $2; sub(/^\*/, "", n); if (tolower(n) == tolower(name)) { print $1; exit } }
        ' "$APP_DIR/SHA256SUMS.txt")"
    fi

    if [[ -n "$EXPECT_SHA" ]]; then
        HASH_CMD=()
        if command -v sha256sum >/dev/null 2>&1; then
            HASH_CMD=(sha256sum)
        elif command -v shasum >/dev/null 2>&1; then
            HASH_CMD=(shasum -a 256)
        else
            echo "error: neither sha256sum nor shasum is available to verify the model." >&2
            exit 1
        fi

        echo "Verifying SHA-256 of $PART_PATH"
        ACTUAL_SHA="$("${HASH_CMD[@]}" "$PART_PATH" | awk '{ print $1 }')"
        ACTUAL_SHA="$(printf '%s' "$ACTUAL_SHA" | tr '[:upper:]' '[:lower:]')"
        EXPECTED_LOWER="$(printf '%s' "$EXPECT_SHA" | tr '[:upper:]' '[:lower:]')"
        if [[ "$ACTUAL_SHA" != "$EXPECTED_LOWER" ]]; then
            echo "error: SHA-256 mismatch for $MODEL_NAME" >&2
            echo "       expected: $EXPECTED_LOWER" >&2
            echo "       actual  : $ACTUAL_SHA" >&2
            rm -f -- "$PART_PATH"
            exit 1
        fi
        echo "SHA-256 verified: $ACTUAL_SHA"
    fi

    mv -f -- "$PART_PATH" "$MODEL_PATH"
fi

echo "Starting ink4060 server [$MODEL_PATH]"
exec "$EXE" --model "$MODEL_PATH" "$@"
