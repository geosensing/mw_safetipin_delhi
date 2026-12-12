check:
	python3 -m unittest -v
	black --check *.py
	isort --check-only *.py
	flake8 *.py
