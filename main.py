"""Run the paper pipeline. All orchestration belongs in PaperRunner."""
import argparse
from pathlib import Path
from paper_runner import PaperRunner


def main():
    parser=argparse.ArgumentParser(description='Generate all implemented DPI paper figures and PDF tables')
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output-directory',type=Path)
    parser.add_argument('--stages',nargs='+',choices=['all',*PaperRunner.STAGES],default=['all'])
    parser.add_argument('--permutations',type=int,default=9999)
    parser.add_argument('--seed',type=int,default=20261121)
    args=parser.parse_args()
    runner=PaperRunner(args.project_root,args.output_directory,args.stages,args.permutations,args.seed)
    return runner.run()


if __name__=='__main__':
    main()
