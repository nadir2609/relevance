# usage: submit.sh file.csv  -> uploads through the site's own form, prints newest submission rows
cd "/c/Users/user/Desktop/hackathon winners/tools"; F="C:/Users/user/Desktop/hackathon winners/subs/$1"; U="https://www.datarace.ai/en/competitions/5e82cc03-e8ca-4bf7-80ea-413404f2a388?tab=submissions"
[ "$(wc -l < "$F")" = 45809 ] || { echo "bad row count"; exit 1; }
npx agent-browser open "$U" >/dev/null; npx agent-browser wait 3500 >/dev/null
npx agent-browser find role button click --name "Submit Prediction" >/dev/null; npx agent-browser wait 1500 >/dev/null
npx agent-browser upload "input[type=file]" "$F"; npx agent-browser wait 2500 >/dev/null
npx agent-browser snapshot -i | tail -8
npx agent-browser find role button click --name "Submit" --exact; npx agent-browser wait 9000 >/dev/null
npx agent-browser open "$U" >/dev/null; npx agent-browser wait 4000 >/dev/null
npx agent-browser get text body | sed -n '/^File name/,/^Featured/p' | grep -v '^\s*$' | head -${2:-12}
