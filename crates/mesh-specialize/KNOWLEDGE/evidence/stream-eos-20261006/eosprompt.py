import tokenizers, jinja2, pathlib
H=pathlib.Path(".")
tok=tokenizers.Tokenizer.from_file(str("ninfer-resources/tokenizer.json"))
env=jinja2.Environment(loader=jinja2.FileSystemLoader("."))
env.globals["raise_exception"]=lambda m:(_ for _ in ()).throw(ValueError(m))
t=env.get_template("chat_template.jinja")
r=t.render(messages=[{"role":"user","content":"What is 2+2? Answer with a single word."}],add_generation_prompt=True,enable_thinking=False)
ids=tok.encode(r,add_special_tokens=False).ids
print(",".join(map(str,ids)))
