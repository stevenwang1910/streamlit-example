import subprocess
import re
import sys
import os

def run(cmd, check=True):
    """执行命令，返回 stdout"""
    print(f"> {cmd}")
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out_bytes, err_bytes = p.communicate()
    try:
        out = out_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        out = out_bytes.decode("cp1252", errors="replace").strip()
    err = err_bytes.decode("utf-8", errors="replace").strip()
    if check and p.returncode != 0:
        print(f"命令失败，返回码 {p.returncode}，错误信息:\n{err}")
        raise RuntimeError(f"Command failed: {cmd}")
    return out

def has_changes():
    """检查是否有任何改动（暂存或未暂存）"""
    status = run("git status --porcelain", check=False)
    return bool(status)

def detect_base_branch():
    """自动检测 main 或 master"""
    branches = run("git branch -a")
    if "main" in branches:
        return "main"
    elif "master" in branches:
        return "master"
    else:
        raise RuntimeError("未检测到 main 或 master 分支")

def get_next_t_branch():
    """获取下一个可用的 t 分支编号"""
    run("git fetch")
    branches = run("git branch -av")
    t_branches = re.findall(r"t(\d{2})", branches)
    numbers = [int(num) for num in t_branches] if t_branches else []
    next_num = max(numbers) + 1 if numbers else 1
    if next_num > 99:
        raise ValueError("t 分支编号超过 t99，无法创建新分支")
    new_branch = f"t{next_num:02d}"
    print(f"最新 t 分支编号: {numbers[-1] if numbers else 'None'}, 将创建新的 t 分支: {new_branch}")
    return new_branch

def get_pr_link(branch_name):
    """获取最新创建的 PR 链接"""
    try:
        out = run(f'gh pr view {branch_name} --json url -q ".url"', check=False)
        if out:
            return out
    except:
        return None

def simple_git_workflow(pr_title, commit_msg):
    """
    简化的 Git 工作流程
    
    参数:
        pr_title (str): PR 标题
        commit_msg (str): 提交信息
    
    返回:
        dict: 包含分支名称和 PR 链接的字典
    """
    print("开始执行 Git 工作流程...")
    
    # 获取下一个分支名称和基础分支
    new_branch = get_next_t_branch()
    base_branch = detect_base_branch()
    print(f"检测到基础分支: {base_branch}")
    
    result = {
        'branch_name': new_branch,
        'pr_url': None,
        'success': False
    }
    
    try:
        # 1. 自动暂存所有改动
        if has_changes():
            print("检测到本地改动，自动暂存所有修改...")
            run("git add -A")
        else:
            print("没有检测到本地改动。")
        
        # 2. 切换到基础分支并拉取最新代码
        print(f"切换到基础分支 {base_branch} 并拉取最新代码...")
        run(f"git checkout {base_branch}")
        run("git pull origin " + base_branch)
        
        # 3. 创建或切换新分支
        branches_list = run("git branch", check=False)
        if new_branch in branches_list:
            run(f"git checkout {new_branch}")
            print(f"分支 {new_branch} 已存在，直接切换。")
        else:
            run(f"git checkout -b {new_branch}")
            print(f"创建新分支 {new_branch} 成功。")
        
        # 4. 提交所有更改
        if has_changes():
            run(f'git commit -m "{commit_msg}"')
            print(f"已提交更改: {commit_msg}")
            
            # 5. 推送分支到远程
            run(f"git push origin {new_branch}")
            print(f"分支 {new_branch} 已推送到远程。")
            
            # 6. 创建 PR
            try:
                run(f'gh pr create --base {base_branch} --head {new_branch} --title "{pr_title}" --body "{commit_msg}"')
                pr_url = get_pr_link(new_branch)
                if pr_url:
                    print(f"PR 创建成功: {pr_url}")
                    result['pr_url'] = pr_url
                else:
                    print("PR 创建成功，但无法获取链接")
            except RuntimeError:
                print("PR 创建失败，可能原因: 无新提交或 PR 已存在")
        else:
            print("没有检测到新的改动，跳过 commit 和 push。")
        
        result['success'] = True
        
    except Exception as e:
        print(f"Git 工作流程执行失败: {e}")
        result['success'] = False
        raise
    
    finally:
        # 自动切回基础分支
        try:
            run(f"git checkout {base_branch}")
            print(f"已切换回基础分支 {base_branch}")
        except RuntimeError:
            print(f"自动切换回 {base_branch} 失败，请手动切换")
    
    return result

def main():
    """主函数 - 命令行入口"""
    if len(sys.argv) < 2:
        print("使用方法: python simplegit.py \"PR标题\" [\"提交信息\"]")
        print("示例: python simplegit.py \"修复用户登录问题\" \"fix: 解决登录验证逻辑错误\"")
        sys.exit(1)
    
    pr_title = sys.argv[1]
    commit_msg = sys.argv[2] if len(sys.argv) > 2 else "add feature"
    
    try:
        result = simple_git_workflow(pr_title, commit_msg)
        
        print("\n" + "="*50)
        print("执行结果:")
        print(f"分支名称: {result['branch_name']}")
        print(f"PR 链接: {result['pr_url'] if result['pr_url'] else '未获取到'}")
        print(f"执行状态: {'成功' if result['success'] else '失败'}")
        print("="*50)
        
    except Exception as e:
        print(f"\n执行失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()