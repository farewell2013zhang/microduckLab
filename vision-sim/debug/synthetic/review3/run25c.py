import sys,runpy
sys.path.insert(0,'/tmp/rv025d/c25c'); import carried_mask  # 025c first on path
script=sys.argv[1]; sys.argv=sys.argv[1:]; runpy.run_path(script,run_name='__main__')
