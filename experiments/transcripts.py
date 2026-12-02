from pathlib import Path
import json

from paths import RECORDS, RUNS
run_dir = RECORDS
sections = [
    'Model test transcripts',
    'Qwen3.5-2B ran on the desktop CPU in both cases. The first run used ordinary input weights. The second run used input weights returned by the Zybo. Each pair below used the same input. The run records contain both lists of generated token IDs and the decoded board output. The original text below is recovered from the identical token sequence. Blank lines and model control tokens are preserved.',
]
records = [*sorted((run_dir/'measurements').glob('[0-9]*.json')), *sorted((run_dir/'lookup').glob('[0-9]*.json'))]
for record in records:
    data = json.loads(record.read_text(encoding='utf-8-sig'))
    assert data['reference_token_ids']==data['board_token_ids']
    assert len(data['reference_token_ids'])==data['generated_token_count']==data['generated_tokens_equal']
    answers = ['Qwen3.5-2B | '+data['name'], 'Input\n'+data['prompt'],
               'Output with original input weights\n'+data['generated_text'],
               'Output with input weights returned by the Zybo\n'+data['generated_text'],
               f"Generated pieces of text: {data['generated_token_count']} | "
               f"Scores compared: {data['compared_scores']:,} | "
               f"Largest score difference: {data['maximum_absolute_score_error']}",
               f"Run record: {record.name}"]
    sections.append('\n\n'.join(answers))
cpu = json.loads((RECORDS/'smol/transcripts.json').read_text(encoding='utf-8-sig'))
board = json.loads((RECORDS/'smol/live_results.json').read_text(encoding='utf-8-sig'))
for test in cpu:
    case=next(c for c in board['cases'] if c['prompt']==test['prompt'])
    assert case['reference_token_ids']==case['board_token_ids']==test['generated_token_ids']
    assert case['generated_text']==test['original_output']==test['packed_output']
    assert case['exact_scores']==case['compared_scores']
    fields = ['SmolLM2-135M | '+case['name'], 'Input\n'+test['prompt'],
              'Output with original weights on the PC\n'+test['original_output'],
              'Output with packed weights on the PC\n'+test['packed_output'],
              'Output with input weights returned by the physical Zybo\n'+case['generated_text'],
              f"Generated pieces of text: {case['generated_token_count']} | Candidate scores compared on the board-fed run: {case['compared_scores']:,} | Largest score difference: {case['maximum_absolute_score_error']}"]
    sections.append('\n\n'.join(fields))
destination = RUNS/'analysis/Model test inputs and outputs.txt'
destination.parent.mkdir(parents=True,exist_ok=True)
destination.write_text(('\n\n'+'='*72+'\n\n').join(sections)+'\n',encoding='utf-8')
print(destination)
