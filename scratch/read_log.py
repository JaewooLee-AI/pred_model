import json

log_path = '/Users/jwlee/.gemini/antigravity-cli/brain/eb0844a9-33b1-4267-911c-ffaa7899bd69/.system_generated/logs/transcript_full.jsonl'

# We want to scan the log for steps where V17 files might have been viewed or written,
# specifically 2_sp500_v17_hybrid_primary.py and 3_sp500_v17_meta_labeling.py
v17_files = ['2_sp500_v17_hybrid_primary.py', '3_sp500_v17_meta_labeling.py']

with open(log_path, 'r', encoding='utf-8') as f:
    for idx, line in enumerate(f):
        try:
            data = json.loads(line)
        except Exception:
            continue
            
        step_type = data.get('type')
        content = data.get('content', '')
        tool_calls = data.get('tool_calls', [])
        
        # Check if the file is mentioned in tool calls
        found = False
        for tc in tool_calls:
            args_str = json.dumps(tc.get('args', {}))
            if any(vf in args_str for vf in v17_files):
                print(f"[{idx}] Step {data.get('step_index')}: Tool call {tc.get('name')} with args {args_str}")
                found = True
                
        # Check if the file content is in content (e.g. view_file result or write_to_file args)
        if any(vf in content for vf in v17_files):
            print(f"[{idx}] Step {data.get('step_index')}: Content mentions V17 files")
            found = True
            
        if found:
            # Print a snippet of the content
            snippet = content[:200] if isinstance(content, str) else str(content)[:200]
            print(f"  Snippet: {snippet}...\n")
